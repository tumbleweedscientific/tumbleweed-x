"""End-to-end Phase 0 ablation unit & CUDA integration tests on genuine 4-layer Qwen4MoE + real Parquet shards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tumbleweed.data_phase0 import (
    PackedPhase0Dataset,
    build_phase0_eval_sets,
    build_stratified_splits,
    format_dna_for_tumbleweed,
    parse_finedna_record,
    reverse_complement_dna,
)
from tumbleweed.phase0_trainer import (
    Phase0TrainConfig,
    compute_chunked_causal_lm_loss,
    run_phase0_ablation,
)
from tumbleweed.qwen4_patch import (
    Phase0PatchConfig,
    bio_doc_ids_context,
    build_tiny_qwen4_for_smoke_test,
    patch_qwen4_for_phase0,
)
from tumbleweed.tokenizer_bio import TumbleweedBioTokenizer
from tumbleweed.vocab_spec import DNA_6MER_OFFSET, DNA_END_ID, DNA_START_ID, EXTENDED_VOCAB_SIZE, QWEN4_BASE_VOCAB_SIZE

QWEN4_DIR = Path("data/models/base/Qwen4-35B-A3B-FP8")
DNA_DIR = Path("data/datasets/phase0/finedna_mid_1.5b")
TEXT_DIR = Path("data/datasets/phase0/fineweb_edu_200m")


def test_finedna_parsing_and_iupac_revcomp() -> None:
    raw = "<fungi_species><protein_coding_region><dna>ACGTNNRYKMSW</dna>"
    meta, seq = parse_finedna_record(raw)
    assert meta == "fungi species; protein coding region"
    assert seq == "ACGTNNRYKMSW"
    # Reverse complement is an exact involution across all IUPAC codes
    rc = reverse_complement_dna(seq)
    assert reverse_complement_dna(rc) == seq
    formatted = format_dna_for_tumbleweed(raw, include_metadata=True, apply_revcomp=False)
    assert formatted.startswith("fungi species; protein coding region\n<|dna_start|>ACGTNNRYKMSW<|dna_end|>")
    stripped = format_dna_for_tumbleweed(raw, include_metadata=False, apply_revcomp=True)
    assert stripped == f"<|dna_start|>{rc}<|dna_end|>"


def test_chunked_causal_lm_loss_matches_full_cross_entropy() -> None:
    torch.manual_seed(7)
    B, T, V = 2, 40, 256
    logits_ref = torch.randn(B, T, V, dtype=torch.bfloat16, requires_grad=True)
    logits_chk = logits_ref.detach().clone().requires_grad_(True)

    # Mix base (<200) and bio (>=200) labels + some -100 boundary masks
    labels = torch.randint(0, V, (B, T))
    labels[:, 0] = -100
    labels[:, 15] = -100

    # Reference full FP32 cross-entropy
    ref_loss = F.cross_entropy(
        logits_ref[:, :-1].reshape(-1, V).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    ref_loss.backward()

    chk_loss, stats = compute_chunked_causal_lm_loss(
        logits_chk,
        labels,
        chunk_tokens=17,
        base_vocab_size=200,
    )
    chk_loss.backward()

    assert torch.allclose(chk_loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_chk.grad.float(), logits_ref.grad.float(), atol=1e-4, rtol=1e-4)
    assert not math.isnan(stats["dna_loss"])
    assert not math.isnan(stats["text_loss"])
    assert stats["dna_tokens"] + stats["text_tokens"] == stats["valid_tokens"]


def test_stratified_splits_and_packed_dataset_on_real_shards() -> None:
    if not (QWEN4_DIR / "tiktoken.model").is_file() or not DNA_DIR.is_dir() or not TEXT_DIR.is_dir():
        pytest.skip("Local Phase 0 model or dataset shards not present")

    tok = TumbleweedBioTokenizer(QWEN4_DIR)
    splits = build_stratified_splits(DNA_DIR, TEXT_DIR, seed=42)

    # Strict zero-leakage between train & val shards
    assert len(splits.dna_val_files) >= 5  # Multiple genomic domains held out
    assert set(splits.dna_train_files).isdisjoint(set(splits.dna_val_files))
    assert set(splits.text_train_files).isdisjoint(set(splits.text_val_files))

    ds = PackedPhase0Dataset(
        dna_files=splits.dna_train_files[:10],
        text_files=splits.text_train_files[:2],
        tokenizer=tok,
        seq_len=256,
        dna_ratio=0.80,
        seed=42,
    )
    it = iter(ds)
    samples = [next(it) for _ in range(4)]
    has_bio = any(bool(s["is_dna_token"].any()) for s in samples)
    has_text = any(bool((~s["is_dna_token"]).any()) for s in samples)
    assert has_bio and has_text
    for s in samples:
        assert s["input_ids"].shape == (256,)
        assert s["doc_ids"].shape == (256,)
        # doc_ids must be non-decreasing per packed window
        assert bool((s["doc_ids"][1:] >= s["doc_ids"][:-1]).all())
        # Whenever doc_ids jumps, labels at the first token of the new doc must be -100
        jumps = (s["doc_ids"][1:] != s["doc_ids"][:-1]).nonzero(as_tuple=False).squeeze(-1) + 1
        for j in jumps.tolist():
            assert int(s["labels"][j].item()) == -100

    eval_sets = build_phase0_eval_sets(
        splits,
        tok,
        seq_len=256,
        num_dna_windows=2,
        num_rc_pairs=2,
        num_text_windows=2,
        seed=42,
    )
    assert len(eval_sets.dna_batches) == 2
    assert len(eval_sets.dna_rc_pairs) == 2
    assert len(eval_sets.text_batches) == 2
    for fwd_b, rev_b in eval_sets.dna_rc_pairs:
        # Exact 6-mer phase-aligned forward and revcomp pairs have identical length!
        assert fwd_b["input_ids"].shape == rev_b["input_ids"].shape


@pytest.mark.parametrize("group", ["A", "B", "C"])
def test_patch_qwen4_ablation_groups_and_base_vocab_invariance(group: str) -> None:
    if not (QWEN4_DIR / "tiktoken.model").is_file():
        pytest.skip("Qwen4 checkpoint not present locally")

    tok = TumbleweedBioTokenizer(QWEN4_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    base_model = build_tiny_qwen4_for_smoke_test(device=device, dtype=dtype, hidden_size=256, num_experts=8, seed=123)
    orig_emb_base = base_model.model.language_model.embed_tokens.weight.detach().clone()
    orig_lm_base = base_model.lm_head.weight.detach().clone()

    patch_cfg = Phase0PatchConfig(
        group=group,
        buckets_per_head=503,
        heads_per_ngram=4,
        head_dim=32,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        enable_activation_checkpointing=True,
    )
    bundle = patch_qwen4_for_phase0(base_model, tok, patch_cfg)

    assert bundle.embed_tokens.weight.shape == (EXTENDED_VOCAB_SIZE, 256)
    assert bundle.lm_head.weight.shape == (EXTENDED_VOCAB_SIZE, 256)
    assert bundle.ple_wrapper.safe_sentinel_id == 248044

    if group == "A":
        assert bundle.bio_engram is None
    elif group == "B":
        assert bundle.bio_engram is not None and not bundle.bio_engram.config.use_dna_canonical_rc
    else:
        assert bundle.bio_engram is not None and bundle.bio_engram.config.use_dna_canonical_rc

    # Ensure frozen text PLE & visual remain untouched
    assert all(not p.requires_grad for p in bundle.ple_wrapper.text_ple.parameters())

    param_groups = bundle.build_optimizer_param_groups(lr_engram=1e-3, lr_embed=1e-3, lr_lora=5e-4, weight_decay=0.05)
    # Verify bio_vocab group has weight_decay == 0.0 so AdamW NEVER decays frozen rows [:248320]
    vocab_grp = [g for g in param_groups if g["name"] == "bio_vocab"][0]
    assert vocab_grp["weight_decay"] == 0.0

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    # Mixed text + DNA packed input with two documents
    x = torch.tensor(
        [[10, 20, 30, DNA_START_ID, DNA_6MER_OFFSET + 5, DNA_6MER_OFFSET + 12, DNA_6MER_OFFSET + 99, DNA_END_ID,
          248044, 55, 66, DNA_START_ID, DNA_6MER_OFFSET + 3, DNA_6MER_OFFSET + 4, DNA_END_ID, 248044]],
        dtype=torch.long,
        device=device,
    )
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(x)

    bundle.model.train()
    init_bio_emb = bundle.embed_tokens.weight[QWEN4_BASE_VOCAB_SIZE:].detach().clone()
    init_bio_lm = bundle.lm_head.weight[QWEN4_BASE_VOCAB_SIZE:].detach().clone()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with bio_doc_ids_context(bundle.ple_wrapper, doc_ids):
            out = bundle.model(input_ids=x, attention_mask=attn_mask, labels=None, use_cache=False)
            loss, _ = compute_chunked_causal_lm_loss(out.logits, x, chunk_tokens=8)
            loss.backward()
        if bundle.bio_engram is not None:
            assert bundle.bio_engram.res_gate.grad is not None
            assert torch.isfinite(bundle.bio_engram.res_gate.grad).all()
        opt.step()

    # CRITICAL INVARIANT: Original 248,320 Qwen4 rows remain BIT-FOR-BIT identical after 2 AdamW steps!
    assert torch.equal(bundle.embed_tokens.weight[:QWEN4_BASE_VOCAB_SIZE], orig_emb_base)
    assert torch.equal(bundle.lm_head.weight[:QWEN4_BASE_VOCAB_SIZE], orig_lm_base)
    # And newly added bio rows DID receive gradients and parameter updates!
    assert bundle.embed_tokens.weight.grad is not None
    assert bundle.embed_tokens.weight.grad[QWEN4_BASE_VOCAB_SIZE:].abs().sum() > 0
    assert not torch.equal(bundle.embed_tokens.weight[QWEN4_BASE_VOCAB_SIZE:], init_bio_emb)
    assert not torch.equal(bundle.lm_head.weight[QWEN4_BASE_VOCAB_SIZE:], init_bio_lm)

    bundle.remove_hooks()


def test_end_to_end_phase0_smoke_run_and_resume(tmp_path: Path) -> None:
    if not (QWEN4_DIR / "tiktoken.model").is_file() or not DNA_DIR.is_dir() or not TEXT_DIR.is_dir():
        pytest.skip("Local Phase 0 model or dataset shards not present")

    out_dir = tmp_path / "phase0_smoke_C"
    cfg1 = Phase0TrainConfig(
        group="C",
        model_dir=str(QWEN4_DIR),
        dna_dir=str(DNA_DIR),
        text_dir=str(TEXT_DIR),
        output_dir=str(out_dir),
        smoke_test=True,
        max_steps=2,
        seq_len=128,
        micro_batch_size=2,
        grad_accum=2,
        max_dna_shards=12,
        max_text_shards=2,
        eval_every_steps=2,
        eval_dna_windows=2,
        eval_rc_pairs=2,
        eval_text_windows=2,
        log_every_steps=1,
        save_every_steps=2,
        swanlab_mode="disabled",
        seed=2026,
    )
    summary1 = run_phase0_ablation(cfg1)
    assert summary1["steps_completed"] == 2
    assert math.isfinite(summary1["final_eval"]["eval/dna_ppl"])
    assert math.isfinite(summary1["final_eval"]["eval/text_ppl"])
    assert (out_dir / "final" / "trainable_delta.safetensors").is_file()
    assert (out_dir / "phase0_summary.json").is_file()

    # Resume seamlessly from the saved checkpoint for 2 more steps (2 -> 4)
    out_dir_resumed = tmp_path / "phase0_smoke_C_resumed"
    cfg2 = Phase0TrainConfig(
        group="C",
        model_dir=str(QWEN4_DIR),
        dna_dir=str(DNA_DIR),
        text_dir=str(TEXT_DIR),
        output_dir=str(out_dir_resumed),
        smoke_test=True,
        max_steps=4,
        seq_len=128,
        micro_batch_size=2,
        grad_accum=2,
        max_dna_shards=12,
        max_text_shards=2,
        eval_every_steps=2,
        eval_dna_windows=2,
        eval_rc_pairs=2,
        eval_text_windows=2,
        log_every_steps=1,
        save_every_steps=4,
        resume_from=str(out_dir / "final"),
        swanlab_mode="disabled",
        seed=2026,
    )
    summary2 = run_phase0_ablation(cfg2)
    assert summary2["steps_completed"] == 4
    assert summary2["tokens_seen"] == summary1["tokens_seen"] * 2
    saved = json.loads((out_dir_resumed / "phase0_summary.json").read_text(encoding="utf-8"))
    assert saved["step0_text_ppl"] == pytest.approx(summary1["step0_text_ppl"])


def test_a100_w8a16_chunked_fp8_experts_matches_bf16_reference() -> None:
    """Verify A100 SM 8.0 W8A16 chunked FP8 grouped_mm + linear forward/backward matches exact BF16."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FP8 W8A16 verification")

    from transformers.integrations import finegrained_fp8 as f8
    from tumbleweed.qwen4_patch import enable_a100_fp8_w8a16_compat

    # Force multi-chunk execution (E=8, each expert 256x256 BF16 = 128 KiB -> budget 300 KiB => chunk=2)
    E, out_d, in_d = 8, 256, 256
    enable_a100_fp8_w8a16_compat(dequant_budget_bytes=300 * 1024)

    torch.manual_seed(11)
    w_fp8 = (torch.randn(E, out_d, in_d, device="cuda", dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    scale = torch.rand(E, out_d // 128, in_d // 128, device="cuda", dtype=torch.float32) * 0.5 + 0.1
    counts = torch.tensor([0, 3, 0, 2, 5, 0, 1, 4], device="cuda", dtype=torch.int32)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_ref = torch.randn(int(counts.sum()), in_d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_w8 = x_ref.detach().clone().requires_grad_(True)

    # Exact BF16 reference
    w_deq = f8._dequantize_fp8_weight(w_fp8, scale, [128, 128], torch.bfloat16)
    outs = []
    start = 0
    for e, cnt in enumerate(counts.tolist()):
        if cnt > 0:
            outs.append(F.linear(x_ref[start : start + cnt], w_deq[e]))
            start += cnt
    y_ref = torch.cat(outs, dim=0)
    y_ref.pow(2).sum().backward()

    # Patched W8A16 FP8GroupedMatmulFunction (both forward and backward chunked!)
    y_w8 = f8.FP8GroupedMatmulFunction.apply(x_w8, w_fp8, scale, offsets, counts, [128, 128])
    y_w8.pow(2).sum().backward()

    assert torch.allclose(y_w8, y_ref, atol=1e-3, rtol=1e-3)
    assert torch.allclose(x_w8.grad, x_ref.grad, atol=1e-2, rtol=1e-2)

    # Also verify W8A16 FP8LinearFunction
    x_lin_ref = torch.randn(4, in_d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_lin_w8 = x_lin_ref.detach().clone().requires_grad_(True)
    yl_ref = F.linear(x_lin_ref, w_deq[0])
    yl_ref.sum().backward()
    yl_w8 = f8.FP8LinearFunction.apply(x_lin_w8, w_fp8[0], scale[0], [128, 128], None, None, False)
    yl_w8.sum().backward()
    assert torch.allclose(yl_w8, yl_ref, atol=1e-3, rtol=1e-3)
    assert torch.allclose(x_lin_w8.grad, x_lin_ref.grad, atol=1e-3, rtol=1e-3)


def test_colab_notebook_all_cells_valid_syntax() -> None:
    """Guardrail: every Python cell passes ast.parse and every %%bash cell passes bash -n."""
    import ast
    import subprocess

    nb_path = Path("notebooks/phase0_colab_ablation.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        if src.lstrip().startswith("%%bash"):
            body = "\n".join(src.splitlines()[1:])
            subprocess.run(["bash", "-n"], input=body, text=True, check=True)
        else:
            ast.parse(src, filename=f"phase0_colab_cell_{idx}.py")
