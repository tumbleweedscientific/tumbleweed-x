"""Unit tests for CanonicalBioEngram (reverse-complement invariance, doc-boundary isolation, GPU grad flow)."""

from __future__ import annotations

import pytest
import torch

from tumbleweed.bio_engram import BioEngramConfig, CanonicalBioEngram
from tumbleweed.vocab_spec import (
    AA_OFFSET,
    DNA_6MER_OFFSET,
    MOL_OFFSET,
    QWEN4_BASE_VOCAB_SIZE,
    dna_revcomp,
    get_default_bio_vocab_spec,
)


def _small_engram(use_rc: bool = True, hc_count: int = 4) -> CanonicalBioEngram:
    cfg = BioEngramConfig(
        hidden_size=128,
        hc_count=hc_count,
        heads_per_ngram=4,
        head_dim=32,  # 8 heads * 32 = 256? Set head_dim=16 -> 8 * 16 = 128 == hidden_size
        buckets_per_head=1009,
        conv_kernel_size=4,
        conv_dilation=2,
        use_dna_canonical_rc=use_rc,
    )
    cfg.head_dim = cfg.hidden_size // cfg.num_heads
    return CanonicalBioEngram(cfg)


def test_zero_init_exact_equivalence() -> None:
    """At step 0, res_gate is 0 so Bio-Engram MUST output exact zeros."""
    engram = _small_engram()
    B, T, hc, D = 2, 16, 4, 128
    h = torch.randn(B, T, hc, D)
    ids = torch.randint(DNA_6MER_OFFSET, DNA_6MER_OFFSET + 4096, (B, T))
    out = engram(h, ids)
    assert out.shape == h.shape
    assert torch.all(out == 0)


def test_text_tokens_receive_exact_zero_even_when_gate_nonzero() -> None:
    engram = _small_engram()
    with torch.no_grad():
        engram.res_gate.fill_(1.0)
        engram.conv1d.weight.fill_(0.1)

    B, T, hc, D = 2, 12, 4, 128
    h = torch.randn(B, T, hc, D)
    # Mix text tokens (pos 0..5) and DNA tokens (pos 6..11)
    ids = torch.cat(
        [
            torch.randint(10, 1000, (B, 6)),
            torch.randint(DNA_6MER_OFFSET, DNA_6MER_OFFSET + 4096, (B, 6)),
        ],
        dim=1,
    )
    out = engram(h, ids)
    # Text positions MUST be strictly 0
    assert torch.all(out[:, :6] == 0)
    # Bio positions MUST be non-zero
    assert out[:, 6:].abs().sum() > 0


def test_dna_canonical_reverse_complement_hash_invariance() -> None:
    """Forward 12-mer/18-mer DNA motif and its reverse complement MUST map to identical hash buckets."""
    spec = get_default_bio_vocab_spec()
    engram_rc = _small_engram(use_rc=True)
    engram_plain = _small_engram(use_rc=False)

    # 18 bp = 3 contiguous 6-mers
    fwd_seq = "ATGCGATCGTAGCTAACG"
    rc_seq = dna_revcomp(fwd_seq)
    assert fwd_seq != rc_seq

    fwd_ids = torch.tensor([[spec.dna_6mer_to_id[fwd_seq[i : i + 6]] for i in (0, 6, 12)]])
    rc_ids = torch.tensor([[spec.dna_6mer_to_id[rc_seq[i : i + 6]] for i in (0, 6, 12)]])

    idx_fwd, _ = engram_rc.compute_hash_indices(fwd_ids)
    idx_rc, _ = engram_rc.compute_hash_indices(rc_ids)
    # At position 2 (covering the full 3-mer = 18bp motif), ALL 3-gram heads (second half) MUST match!
    h_per = engram_rc.config.heads_per_ngram
    assert torch.equal(idx_fwd[0, 2, h_per:], idx_rc[0, 2, h_per:])

    # And for 2-mer (12bp) ATGCGATCGTAG vs its RC CTACGATCGCAT:
    fwd12 = "ATGCGATCGTAG"
    rc12 = dna_revcomp(fwd12)
    f12_ids = torch.tensor([[spec.dna_6mer_to_id[fwd12[:6]], spec.dna_6mer_to_id[fwd12[6:]]]])
    r12_ids = torch.tensor([[spec.dna_6mer_to_id[rc12[:6]], spec.dna_6mer_to_id[rc12[6:]]]])
    i_f12, _ = engram_rc.compute_hash_indices(f12_ids)
    i_r12, _ = engram_rc.compute_hash_indices(r12_ids)
    assert torch.equal(i_f12[0, 1, :h_per], i_r12[0, 1, :h_per])

    # Contrast: without canonical RC (Group B ablation), buckets differ!
    p_f12, _ = engram_plain.compute_hash_indices(f12_ids)
    p_r12, _ = engram_plain.compute_hash_indices(r12_ids)
    assert not torch.equal(p_f12[0, 1, :h_per], p_r12[0, 1, :h_per])


def test_packed_document_boundary_isolation() -> None:
    """Changing document 0 MUST NOT alter Bio-Engram outputs on packed document 1."""
    engram = _small_engram()
    with torch.no_grad():
        engram.res_gate.fill_(0.5)
        engram.conv1d.weight.fill_(0.2)

    doc1_ids = torch.tensor([[DNA_6MER_OFFSET + 10, DNA_6MER_OFFSET + 20, DNA_6MER_OFFSET + 30, DNA_6MER_OFFSET + 40]])
    doc0_a = torch.tensor([[DNA_6MER_OFFSET + 1, DNA_6MER_OFFSET + 2, DNA_6MER_OFFSET + 3, DNA_6MER_OFFSET + 4]])
    doc0_b = torch.tensor([[DNA_6MER_OFFSET + 99, DNA_6MER_OFFSET + 88, DNA_6MER_OFFSET + 77, DNA_6MER_OFFSET + 66]])

    ids_a = torch.cat([doc0_a, doc1_ids], dim=1)
    ids_b = torch.cat([doc0_b, doc1_ids], dim=1)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

    torch.manual_seed(0)
    h = torch.randn(1, 8, 4, 128)
    out_a = engram(h, ids_a, doc_ids=doc_ids)
    out_b = engram(h, ids_b, doc_ids=doc_ids)
    assert torch.allclose(out_a[:, 4:], out_b[:, 4:], atol=1e-6)


def test_multimodal_gradients_and_cuda_bf16() -> None:
    """Verify backward gradient flow across DNA + AA + SMILES tokens (on CUDA RTX 5090 if available)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    engram = _small_engram().to(device=device, dtype=dtype)
    with torch.no_grad():
        engram.res_gate.fill_(0.25)

    ids = torch.tensor(
        [[
            100, 200,  # text
            DNA_6MER_OFFSET + 5, DNA_6MER_OFFSET + 17, DNA_6MER_OFFSET + 42,  # DNA
            AA_OFFSET + 1, AA_OFFSET + 8, AA_OFFSET + 12,  # AA
            MOL_OFFSET + 0, MOL_OFFSET + 2, MOL_OFFSET + 5,  # SMILES
        ]],
        device=device,
    )
    h = torch.randn(1, ids.shape[1], 4, 128, device=device, dtype=dtype, requires_grad=True)
    out = engram(h, ids)
    loss = out.float().pow(2).mean()
    loss.backward()

    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert engram.res_gate.grad is not None and engram.res_gate.grad.abs().sum() > 0
    assert engram.table.weight.grad is not None and engram.table.weight.grad.abs().sum() > 0
