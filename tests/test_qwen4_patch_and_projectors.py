"""Unit tests for Qwen4 embedding expansion, Text-Engram bypass, OmniBioProjectors, delta checkpoints, and SwanLab."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tumbleweed.bio_engram import BioEngramConfig, CanonicalBioEngram
from tumbleweed.projectors import OmniBioProjectors
from tumbleweed.qwen4_patch import (
    CPUOffloadFP8TextEngram,
    TextEngramBypassAndBioEngram,
    expand_embeddings_and_lm_head,
    load_trainable_delta,
    save_trainable_delta,
)
from tumbleweed.tokenizer_bio import TumbleweedBioTokenizer
from tumbleweed.tracking import SwanLabConfig, SwanLabTracker
from tumbleweed.vocab_spec import (
    AA_PAD_ID,
    DNA_6MER_OFFSET,
    DNA_PAD_ID,
    EXTENDED_VOCAB_SIZE,
    MOL_PAD_ID,
    QWEN4_BASE_VOCAB_SIZE,
)

QWEN4_DIR = Path("data/models/base/Qwen4-35B-A3B-FP8")


class _StrictMockTextPLE(nn.Module):
    """Simulates Qwen4's frozen layers.1.ple, raising IndexError if ANY token_id >= 248320 leaks in."""

    def __init__(self, hidden_size: int = 128, hc_count: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hc_count = hc_count

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if bool((input_ids >= QWEN4_BASE_VOCAB_SIZE).any()):
            raise IndexError("OOB token ID leaked into frozen Qwen4 Text Engram!")
        return self.proj(hidden_states)


def test_text_engram_bypass_blocks_oob_and_isolates_bio_positions() -> None:
    text_ple = _StrictMockTextPLE(hidden_size=128, hc_count=4)
    bio_cfg = BioEngramConfig(hidden_size=128, hc_count=4, heads_per_ngram=4, head_dim=16, buckets_per_head=503)
    bio_engram = CanonicalBioEngram(bio_cfg)
    with torch.no_grad():
        bio_engram.res_gate.fill_(0.5)

    wrapped = TextEngramBypassAndBioEngram(text_ple=text_ple, bio_engram=bio_engram)
    # Frozen text PLE parameters must have requires_grad == False
    assert all(not p.requires_grad for p in wrapped.text_ple.parameters())
    assert any(p.requires_grad for p in wrapped.bio_engram.parameters())

    h = torch.randn(1, 8, 4, 128)
    ids = torch.tensor([[10, 20, 30, 40, DNA_6MER_OFFSET + 1, DNA_6MER_OFFSET + 2, DNA_6MER_OFFSET + 3, DNA_6MER_OFFSET + 4]])
    out = wrapped(h, ids)
    assert out.shape == h.shape

    # On text tokens (0..3), output must equal unmodified text_ple output exactly!
    with torch.no_grad():
        ref_text = text_ple(h, torch.where(ids >= QWEN4_BASE_VOCAB_SIZE, torch.zeros_like(ids), ids))
    assert torch.allclose(out[:, :4], ref_text[:, :4], atol=1e-6)


def test_omni_bio_projectors_scatter_injection() -> None:
    proj = OmniBioProjectors(
        hidden_size=128,
        dna_in_dim=64,
        aa_in_dim=96,
        mol_in_dim=32,
        dna_latents=4,
        aa_latents=3,
        mol_latents=2,
        num_heads=4,
        num_layers=1,
    )
    # Sequence with 4 DNA pads, 3 AA pads, 2 Mol pads
    ids = torch.tensor([[
        10, DNA_PAD_ID, DNA_PAD_ID, DNA_PAD_ID, DNA_PAD_ID,
        20, AA_PAD_ID, AA_PAD_ID, AA_PAD_ID,
        30, MOL_PAD_ID, MOL_PAD_ID, 40,
    ]])
    base_embeds = torch.zeros(1, ids.shape[1], 128)
    dna_feat = torch.randn(1, 10, 64)
    aa_feat = torch.randn(1, 8, 96)
    mol_feat = torch.randn(1, 6, 32)

    fused = proj.inject_bio_features(
        base_embeds,
        ids,
        dna_features=dna_feat,
        aa_features=aa_feat,
        mol_features=mol_feat,
    )
    # Untouched text slots stay 0; injected bio pad slots are non-zero
    assert torch.all(fused[0, 0] == 0)
    assert torch.all(fused[0, 5] == 0)
    assert torch.all(fused[0, 9] == 0)
    assert torch.all(fused[0, 12] == 0)
    assert fused[0, 1:5].abs().sum() > 0
    assert fused[0, 6:9].abs().sum() > 0
    assert fused[0, 10:12].abs().sum() > 0

    # Backward through all 3 modality projectors
    fused.pow(2).mean().backward()
    assert proj.dna_proj.out_scale.grad is not None
    assert proj.aa_proj.out_scale.grad is not None
    assert proj.mol_proj.out_scale.grad is not None


def test_embedding_expansion_subword_init_freeze_and_delta_ckpt(tmp_path: Path) -> None:
    if not (QWEN4_DIR / "tiktoken.model").is_file():
        pytest.skip("Qwen4-35B-A3B-FP8 checkpoint not present locally")
    tok = TumbleweedBioTokenizer(QWEN4_DIR)

    # Use small hidden_dim=32 with real 248,320 vocab size to verify fast in RAM
    old_emb = nn.Embedding(QWEN4_BASE_VOCAB_SIZE, 32, dtype=torch.bfloat16)
    old_lm = nn.Linear(32, QWEN4_BASE_VOCAB_SIZE, bias=False, dtype=torch.bfloat16)
    new_emb, new_lm, hooks = expand_embeddings_and_lm_head(old_emb, old_lm, tok, freeze_base_rows=True)

    assert new_emb.weight.shape == (EXTENDED_VOCAB_SIZE, 32)
    assert new_lm.weight.shape == (EXTENDED_VOCAB_SIZE, 32)
    assert torch.equal(new_emb.weight[:QWEN4_BASE_VOCAB_SIZE], old_emb.weight)
    assert torch.equal(new_lm.weight[:QWEN4_BASE_VOCAB_SIZE], old_lm.weight)

    # Verify gradient hook locks rows [:248320] to exact 0 while allowing [248320:] to train!
    mixed_ids = torch.tensor([[100, 500, DNA_6MER_OFFSET + 1, DNA_6MER_OFFSET + 2]])
    x = new_emb(mixed_ids)
    logits = new_lm(x)
    logits.float().pow(2).mean().backward()

    assert torch.all(new_emb.weight.grad[:QWEN4_BASE_VOCAB_SIZE] == 0)
    assert new_emb.weight.grad[QWEN4_BASE_VOCAB_SIZE:].abs().sum() > 0
    assert torch.all(new_lm.weight.grad[:QWEN4_BASE_VOCAB_SIZE] == 0)
    assert new_lm.weight.grad[QWEN4_BASE_VOCAB_SIZE:].abs().sum() > 0

    # Verify compact delta checkpoint saves ONLY the 5,760 new rows (~737 KB), not all 254,080 rows!
    container = nn.Module()
    container.embed_tokens = new_emb
    container.lm_head = new_lm
    ckpt_file = tmp_path / "delta.safetensors"
    n_saved = save_trainable_delta(container, ckpt_file)
    assert n_saved == 2
    assert ckpt_file.stat().st_size < 1_000_000  # < 1 MB instead of > 30 MB

    # Corrupt bio rows and confirm load_trainable_delta restores them bit-for-bit
    expected_emb = new_emb.weight[QWEN4_BASE_VOCAB_SIZE:].detach().clone()
    with torch.no_grad():
        new_emb.weight[QWEN4_BASE_VOCAB_SIZE:].zero_()
    load_trainable_delta(container, ckpt_file)
    assert torch.equal(new_emb.weight[QWEN4_BASE_VOCAB_SIZE:], expected_emb)

    for h in hooks:
        h.remove()


def test_cpu_offload_fp8_engram_on_real_qwen4_shard() -> None:
    """Verify CPUOffloadFP8TextEngram loads real FP8 shard_0 from downloaded Qwen4-35B-A3B-FP8."""
    if not (QWEN4_DIR / "model.safetensors.index.json").is_file():
        pytest.skip("Qwen4-35B-A3B-FP8 checkpoint not present locally")

    # Load just 2 shards (2 * 160 MB = 320 MB) to test real FP8 gather + dequantization fast!
    offload = CPUOffloadFP8TextEngram.from_qwen4_fp8_dir(QWEN4_DIR, max_shards=2)
    assert len(offload.shards) == 2
    assert offload.shards[0].device.type == "cpu"

    target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = torch.tensor([[0, 100, offload.shard_rows + 5]])
    gathered = offload.gather_flat_indices(idx, target_device=target_dev, target_dtype=torch.bfloat16)
    assert gathered.shape == (1, 3, 128)
    assert gathered.device.type == target_dev.type
    assert torch.isfinite(gathered.float()).all()


def test_swanlab_tracker_disabled_mode_safe() -> None:
    bio_cfg = BioEngramConfig(hidden_size=64, hc_count=4, heads_per_ngram=2, head_dim=16, buckets_per_head=101)
    bio_engram = CanonicalBioEngram(bio_cfg)
    proj = OmniBioProjectors(hidden_size=64, dna_in_dim=32, aa_in_dim=32, mol_in_dim=32, dna_latents=2, aa_latents=2, mol_latents=2, num_heads=2, num_layers=1)

    with SwanLabTracker(SwanLabConfig(project="tumbleweed-x", experiment_name="unit-test", mode="disabled")) as tracker:
        tracker.log({"loss": 1.23}, step=1)
        tracker.log_bio_engram_stats(bio_engram, step=1)
        tracker.log_projector_stats(proj, step=1)
