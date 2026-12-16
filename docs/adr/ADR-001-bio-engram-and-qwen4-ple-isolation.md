# ADR-001: Standalone Layer-2 Canonical Bio-Engram & Qwen4 Text PLE Isolation

- **Status**: Accepted & Verified (25/25 unit & RTX 5090 CUDA tests passing)
- **Date**: 2026-12-16
- **Related Code**: [src/tumbleweed/bio_engram.py](../../src/tumbleweed/bio_engram.py), [src/tumbleweed/qwen4_patch.py](../../src/tumbleweed/qwen4_patch.py)

---

## Context

`Qwen/Qwen4-35B-A3B-FP8` contains a massive **20.5B-parameter** Per-Layer Embedding (PLE / Engram) table attached at 1-based layer 2 (`ple_layer_ids = [2]` → 0-based `model.language_model.layers[1].ple`, class `Qwen4MoeTextPLELayer`).

Directly resizing or unfreezing this native 20.5B text Engram is prohibitive on personal budgets (~20.5 GB FP8 / ~41 GB BF16 / ~164 GB FP32 AdamW) and risks catastrophic forgetting of general language knowledge. At the same time, passing extended biological token IDs (`input_ids >= 248,320`) into the unmodified text PLE causes out-of-range hashing / vocabulary assumptions and contaminates adjacent English n-grams.

## Verified `transformers==5.27.1` Internals

Inspecting `transformers/models/qwen4_moe/modeling_qwen4_moe.py` revealed three critical runtime behaviors:

1. **Exact `Qwen4MoeTextPLELayer.forward` signature** (lines 970–992, called by `Qwen4MoeTextDecoderLayer.forward` at line 1551):
   ```python
   hidden_states = hidden_states + self.ple(
       hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
   )
   ```
   where `hidden_states` has flattened 4-stream Hyper-Connection shape `[B, T, hc_count * hidden_size]` (`[B, T, 8192]`).
2. **Segment boundary sentinel in `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos`** (lines 830–852):
   - Qwen4 uses `self.eos_token_id` (`248044`, `<|endoftext|>`) as the hard n-gram segment reset boundary.
   - Replacing bio tokens with `0` (token `"!"`) instead of `248044` would cause the first English token *after* `<|dna_end|>` to hash a spurious bigram `(0, text_tok)`!
3. **`causal_conv1d_fn` hard failure on `seq_idx` without compiled C++ kernels**:
   - Passing `seq_idx` into `model(..., seq_idx=doc_ids)` forwards `seq_idx` into `Qwen4MoeTextPLELayer._short_conv` and `Qwen4MoeTextGatedDeltaNet`.
   - When the optional `causal-conv1d` CUDA extension is absent or ABI-mismatched, `transformers` falls back to PyTorch and **raises**:
     `ValueError: causal_conv1d_fn can't keep packed sequences apart without causal_conv1d`.

## Decision

1. **Keep Qwen4's 20.5B Text PLE 100% frozen and CPU-offloaded**, and attach an independent compact **~256M-parameter `CanonicalBioEngram`** (`16 heads × 125,003 prime buckets × 128 dim`, `~512 MB BF16`, `Zero-Init` per-branch residual gate `res_gate = 0`) in parallel via `TextEngramBypassAndBioEngram`.
2. **Enforce bidirectional text/bio isolation inside `TextEngramBypassAndBioEngram.forward`**:
   - **Bio → Text protection**: Replace bio token IDs (`input_ids >= 248320`) with `eos_token_id` (`248044`, auto-detected from `text_ple.ple_embedding.eos_token_id`) before calling `self.text_ple`, AND mask `conv_mask = conv_mask & (~is_bio)` so bio positions zero `gated_value` *before* `text_ple._short_conv` runs.
   - **Text → Bio protection**: Multiply `text_delta` by `(~is_bio)` *after* `self.text_ple` returns so preceding English tokens cannot smear into bio positions through `text_ple`'s dilated `conv1d`.
   - Support `bio_engram=None` so **Phase 0 Group A (Baseline)** still gets safe OOB bypass on bio tokens with zero Bio-Engram delta.
3. **Pass packed `doc_ids` through `bio_doc_ids_context(ple_wrapper, doc_ids)` instead of `seq_idx`**:
   - Separates packed documents with Qwen4's native `<|endoftext|>` (`248044`), which resets Qwen4's text PLE n-grams natively without requiring `causal-conv1d`.
   - Delivers exact `doc_ids` to `CanonicalBioEngram` (masking both n-gram shifts and causal dilated `conv1d` taps across document boundaries).
   - **Mandatory Activation-Checkpointing Rule**: Wrap **both** `model(...)` forward **and** `loss.backward()` inside `with bio_doc_ids_context(bundle.ple_wrapper, doc_ids):` so gradient-checkpointed recomputation of layer 1 sees the exact same `doc_ids` tensor.
4. **Canonical biological hashing inside `CanonicalBioEngram`**:
   - DNA 6-mers (`248,352..252,447`): $O(1)$ GPU LUT reverse-complement canonicalization (`use_dna_canonical_rc=True` in Group C; `False` in Group B ablation).
   - AA residues (`253,828..253,859`): Dual-view heads (half exact residue, half 7-class physicochemical reduced alphabet).
   - SMILES (`253,860..254,019`): Modality-salted 2-gram/3-gram functional-group hashing.

## Consequences & Verification

- **Step-0 exact equivalence**: Because `res_gate` is zero-initialized, step-0 outputs on pure text match unmodified Qwen4 bit-for-bit.
- **Zero C++ kernel fragility**: Training runs seamlessly with or without `causal-conv1d` / `flash-linear-attention` installed (installing them on Colab H100 gives a pure speed boost without changing correctness).
- **Verified by**: `tests/test_bio_engram.py` and `tests/test_phase0_trainer.py::test_patch_qwen4_ablation_groups_and_base_vocab_invariance`.
