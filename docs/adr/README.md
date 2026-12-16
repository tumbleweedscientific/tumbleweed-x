# Tumbleweed-X Architecture Decision Records (ADRs)

> **For AI Agents & Contributors (Read First)**: This directory captures **empirically verified** architectural decisions, `Qwen4-35B-A3B-FP8` + `transformers>=5.27` internals, dataset quirks, hardware constraints, and operational pitfalls encountered while building Tumbleweed-X. Consult these ADRs before modifying model surgery, vocabulary, data pipelines, or Colab/Modal training scripts so you do not re-hit solved failure modes.

---

## ADR Index

| ID | Title | Status | Key Invariant / Pitfall Prevented |
| :--- | :--- | :---: | :--- |
| [ADR-001](ADR-001-bio-engram-and-qwen4-ple-isolation.md) | Standalone Layer-2 Canonical Bio-Engram & Qwen4 Text PLE Isolation | Accepted | Bidirectional text/bio isolation via `eos_token_id=248044` + `conv_mask`; `bio_doc_ids_context` avoids `causal_conv1d` `seq_idx` crash |
| [ADR-002](ADR-002-vocab-expansion-and-base-row-invariance.md) | Contiguous 254,080 Bio-Vocab Expansion & Bit-Exact Base Row Freeze | Accepted | Lossless 160-token atom-level SMILES; **AdamW `weight_decay=0.0`** on `embed_tokens`/`lm_head` + post-PEFT hook installation so base `[:248320]` rows never drift |
| [ADR-003](ADR-003-qwen4-fp8-hardware-and-memory-budget.md) | Qwen4-35B-A3B-FP8 Hardware (SM ≥ 8.9), Quantization & VRAM Budget | Accepted | **H100 (SM 9.0) vs A100 (SM 8.0) FP8 dequantization OOM trap**; BF16 LoRA white-list; `_no_placement_params` CPU PLE; `activation_checkpointing_kwargs`; chunked FP32 loss |
| [ADR-004](ADR-004-data-normalization-splits-and-downloads.md) | Bio Dataset Normalization, Stratified Splits & Resilient Downloads | Accepted | `FineDNA` `<species><dna>` tags & domain-ordered shards; `HF_HUB_DISABLE_XET=1`; `PyTDC` NumPy 1.x isolation; UniProt HTTPS mirrors; `tmux` stale proxy cert cleanup |
| [ADR-005](ADR-005-colab-cli-headless-execution-and-swanlab.md) | Headless `colab` CLI Execution, Checkpoint Survival & SwanLab Hygiene | Accepted | `colab exec --timeout 0`; `--env` vs `%%bash` collision; headless Drive/Secrets fallback; SwanLab `cloud`/`offline`/`disabled` modes; zero-secret policy |

---

## Agent Quick-Check Checklist (Before Editing or Launching Runs)

1. **Never pass `seq_idx` into `Qwen4MoeForConditionalGeneration.forward`** unless you have confirmed compiled `causal-conv1d` C++ kernels are active — use `bio_doc_ids_context(ple_wrapper, doc_ids)` wrapping **both** `forward` and `loss.backward()` (ADR-001).
2. **Never set `weight_decay > 0` on `embed_tokens` or `lm_head`** while base rows `[:248320]` are frozen via gradient hook, and **never** use PEFT `modules_to_save` on embeddings (ADR-002).
3. **Never launch `Qwen4-35B-A3B-FP8` training on A100 (SM 8.0)** expecting FP8 VRAM footprint — `transformers` auto-dequantizes FP8 to BF16 on `SM < 8.9`. Use **Colab H100 80GB High-RAM (SM 9.0)** or **Modal H200/B200** (ADR-003).
4. **Never pass `gradient_checkpointing_kwargs` to `activation_checkpointing_enable`** in `transformers>=5.27` — the parameter name is `activation_checkpointing_kwargs` (ADR-003).
5. **Never split `finedna_mid_1.5b` naively by tail shards** — shards are grouped by taxonomic domain (`source_config`); always use `build_stratified_splits` (ADR-004).
6. **Never download multi-shard 50GB+ models with default `hf-xet` on flaky networks** — set `HF_HUB_DISABLE_XET=1` (ADR-004).
7. **Never run `colab exec` on long training/download jobs with the default 30s timeout** — always pass `--timeout 0`, and never combine `--env` on the same `colab exec` invocation as a `%%bash` cell (ADR-005).
8. **Never commit `SWANLAB_API_KEY` or `HF_TOKEN`**; always push to `git@github.com:tumbleweedscientific/tumbleweed-x.git` (`main`).
