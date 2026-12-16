# ADR-003: Qwen4-35B-A3B-FP8 Hardware (SM ≥ 8.9), Quantization & VRAM Budget

- **Status**: Accepted & Verified against `Qwen4-35B-A3B-FP8/config.json` & `transformers==5.27.1`
- **Date**: 2026-12-16
- **Related Code**: [src/tumbleweed/qwen4_patch.py](../../src/tumbleweed/qwen4_patch.py), [src/tumbleweed/phase0_trainer.py](../../src/tumbleweed/phase0_trainer.py)

---

## Context

`Qwen/Qwen4-35B-A3B-FP8` is a 57B-total-parameter checkpoint (35B MoE backbone + 20.5B CPU-offloadable text PLE + 0.45B vision tower + ignored MTP head) quantized with block-wise FP8 (`weight_block_size=[128, 128]`). Running Phase 0 ablation on a single 80 GB Colab GPU requires knowing the *exact* quantization, placement, and `transformers` 5.27 runtime constraints.

## Key Empirical Findings (Verified Directly in `transformers==5.27.1`)

### 1. Native FP8 (`SM >= 8.9`) vs **A100 80GB (`SM 8.0`) W8A16 Breakthrough**
Inspecting `transformers/quantizers/quantizer_finegrained_fp8.py` (lines 48–58):
```python
if (major < 8) or (major == 8 and minor < 9):
    logger.warning_once("FP8 quantized models is only supported on GPUs with compute capability >= 8.9 ...")
    self.quantization_config.dequantize = True
```
- **Default `transformers` trap on Colab A100 80GB (`SM 8.0`)**: `FineGrainedFP8HfQuantizer` automatically flips `dequantize = True` at load time, expanding all 256 routed FP8 experts to **~70 GB BF16** permanently in VRAM → **OOM during training**.
- **Our Lossless A100 W8A16 Solution (`enable_a100_fp8_w8a16_compat()` in `qwen4_patch.py`)**:
  - Automatically activates on `SM 8.0..8.8` (Ampere A100-SXM4-80GB) inside `load_qwen4_base_model()`.
  - Keeps all 256 frozen routed experts stored in compact **FP8 (`~35 GB VRAM`)** and the 20.5B text PLE in **FP8 (`~20.5 GB Host RAM`)**.
  - Replaces FP8 forward matmuls with chunked on-the-fly `_dequantize_fp8_weight` (peak temporary buffer **≤ 512 MiB per layer**, freed immediately) → A100 native BF16 Tensor Core `_grouped_mm` / `F.linear` (mirroring `transformers`'s own FP8 backward pass, verified **exact `0.0` numerical diff** on forward & backward!).
  - Result: **Phase 0 runs smoothly on BOTH Colab A100-SXM4-80GB High-RAM (~55 GB peak VRAM) AND H100/G4/H200/B200!**

### 2. Attention & Shared Expert Are Unquantized BF16 (Native LoRA Compatible!)
Inspecting `Qwen4-35B-A3B-FP8/config.json` (`quantization_config.modules_to_not_convert`):
- `lm_head`, `model.language_model.embed_tokens`: **BF16**
- All 30 `linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj}`: **BF16**
- All 10 `self_attn.{q_proj, k_proj, v_proj, o_proj}`: **BF16**
- All 40 `mlp.shared_expert.{gate_proj, up_proj, down_proj}`: **BF16**
- Only the 256 routed `mlp.experts` and 128-shard `layers.1.ple` are FP8.
- **Decision**: Apply PEFT LoRA strictly via `PHASE0_LORA_TARGET_REGEX` targeting only Attention (`self_attn` + `linear_attn`) and `mlp.shared_expert`, with a post-attach assertion ensuring zero LoRA hits on `.visual.`, `.ple.`, `.bio_engram.`, or `.experts.`. Zero FP8-LoRA kernel friction!

### 3. `_no_placement_params` & High-RAM Requirement
- `Qwen4MoePreTrainedModel._no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]` (`modeling_qwen4_moe.py:1009`) automatically excludes the 20.5 GB text PLE table from GPU placement **when `device_map="auto"` is passed** (`transformers/integrations/accelerate.py:351`).
- During loading, `conversion_mapping` concatenates the 128 FP8 shards (`shard_0..127`) in Host CPU RAM (brief ~2× peak ≈ 45–60 GB CPU RAM).
- **Decision**: Always load via `from_pretrained(..., device_map="auto", dtype=torch.bfloat16, low_cpu_mem_usage=True)` and require **Colab High-RAM (~167 GB Host RAM)**.

### 4. `transformers==5.27.1` Activation Checkpointing API Change
- `gradient_checkpointing_enable` is deprecated in favor of `activation_checkpointing_enable`.
- **Trap caught in RTX 5090 testing**: `PreTrainedModel.activation_checkpointing_enable` rejects `gradient_checkpointing_kwargs` (`TypeError`) — its exact argument name is `activation_checkpointing_kwargs={"use_reentrant": False}`!
- **Decision**: `patch_qwen4_for_phase0` detects `hasattr(model, "activation_checkpointing_enable")` and passes `activation_checkpointing_kwargs={"use_reentrant": False}` (falling back to `gradient_checkpointing_enable(gradient_checkpointing_kwargs=...)` on older versions).

### 5. Chunked FP32 Cross-Entropy & 8-bit AdamW for 80 GB Headroom
- At `vocab_size = 254,080`, `micro_batch_size = 2`, `seq_len = 2048`, casting the full logits tensor to FP32 materializes **4.16 GB** in one shot.
- `compute_chunked_causal_lm_loss(..., chunk_tokens=1024)` slices `[B*(T-1), V]` into 1,024-token chunks (~1.0 GB peak FP32), matching full `F.cross_entropy` to `1e-5` (verified by unit test) while computing detached per-modality `train/dna_loss` and `train/text_loss` at zero extra forward cost.
- Optional `--optim adamw_8bit` (`bitsandbytes`) cuts optimizer states for `[254080, 2048]` `embed_tokens` + `lm_head` + 256M `Bio-Engram` from ~11 GB down to ~3 GB.

## Verified H100 80GB VRAM Budget Summary

| Component | FP32 AdamW | `adamw_8bit` (Recommended) |
| :--- | ---: | ---: |
| Frozen Qwen4-35B-A3B-FP8 backbone (20.5 GB text PLE on CPU) | ~35.0 GB | ~35.0 GB |
| Trainable BF16 `embed_tokens` + `lm_head` + `Bio-Engram` (256M) + LoRA (weights + grads) | ~5.4 GB | ~5.4 GB |
| Optimizer states | ~11.0 GB | ~3.0 GB |
| Checkpointed activations + chunked FP32 loss (`bs=2, seq_len=2048`) | ~11.0 GB | ~11.0 GB |
| **Estimated Peak GPU VRAM** | **~62.4 GB** | **~54.4 GB** |
