# ADR-002: Contiguous 254,080 Bio-Vocab Expansion & Bit-Exact Base Row Freeze

- **Status**: Accepted & Verified (25/25 unit & RTX 5090 CUDA tests passing)
- **Date**: 2026-12-16
- **Related Code**: [src/tumbleweed/vocab_spec.py](../../src/tumbleweed/vocab_spec.py), [src/tumbleweed/tokenizer_bio.py](../../src/tumbleweed/tokenizer_bio.py), [src/tumbleweed/qwen4_patch.py](../../src/tumbleweed/qwen4_patch.py)

---

## Context

`Qwen4-35B-A3B` uses an untied (`tie_word_embeddings=False`), unquantized BF16 `embed_tokens` and `lm_head` with `vocab_size = 248,320` (`0..248,043` base tiktoken BPE, `248,044..248,076` Qwen4 control specials including `<think>`/`</think>`, `248,077..248,319` reserved).

Extending this vocabulary for DNA, Amino Acids (AA), and small molecules (SMILES) faces four pitfalls:
1. Contaminating ordinary English/Chinese/code text with bio tokens.
2. Breaking `Qwen4ChatEncoder` control-token security (`<|im_end|>` injection) or XGrammar contiguous ID assumptions.
3. Corrupting the original 248,320 rows during optimization (either via PEFT `modules_to_save` bloat or **decoupled AdamW weight decay**!).
4. Over-expanding SMILES into BPE merges that fracture functional groups and hurt atom-level editing.

## Decision

### 1. Locked Contiguous 254,080 Layout (`+5,760` tokens = `1985 × 128`)

| Token ID Range | Count | Allocation | Rationale |
| :--- | ---: | :--- | :--- |
| `0 .. 248,319` | 248,320 | Original Qwen4 vocab | 100% untouched; zero index shift |
| `248,320 .. 248,351` | 32 | Bio Special Tokens | Modality start/end/feat/pad + variant/pocket/answer tags + 8 reserved |
| `248,352 .. 252,447` | 4,096 | DNA 6-mers (`4^6`) | 6× compression; exact GPU RC LUT; training-time 0..5 bp random phase shift counters 1-bp indels |
| `252,448 .. 253,811` | 1,364 | DNA 1..5-mer tails | Lossless termination & random-phase prefix encoding |
| `253,812 .. 253,827` | 16 | DNA IUPAC (`N,R,Y,K,M,S,W,...`) | Verified present in `FineDNA` shards; zero OOV |
| `253,828 .. 253,859` | 32 | Single-residue AA | Exact 1-token-per-residue alignment for mutations & `ESMC-600M` |
| `253,860 .. 254,019` | 160 | Atom-level SMILES | **Why 160 instead of 256 BPE?** All organic/drug-like SMILES atoms, charges, chiral brackets (`[C@@H]`, `[nH]`), bonds, branches, and ring closures fit cleanly in ~160 tokens; exotic brackets (e.g. `[195Pt+2]`) fall back via lossless inner-bracket decomposition. Preserves exact atom-level editing and pairs cleanly with `CanonicalBioEngram` 2/3-gram functional-group hashing |
| `254,020 .. 254,079` | 60 | Hardware padding | Pads total vocab to exact multiple of 128 for Tensor Core efficiency |

### 2. Modal-Delimited Tokenization & Chat Security
- `TumbleweedBioTokenizer` parses bio tokens **strictly inside** `<|dna_start|>...<|dna_end|>`, `<|aa_start|>...<|aa_end|>`, `<|mol_start|>...<|mol_end|>`.
- Implements Qwen4's `TokenizerProtocol.tokenize_segment(..., allow_special=False)` so untrusted text cannot forge `<|im_end|>`, while English replay (`fineweb_edu_200m`) sets `parse_bio=False` so stray web HTML never triggers bio tokens.

### 3. Critical Pitfall Solved: Decoupled AdamW Weight Decay & PEFT Wrapping Order

Three subtle bugs that silently corrupt or bloat training if missed:

1. **AdamW Decoupled Weight Decay Trap (CRITICAL)**:
   - Registering a backward gradient hook `grad[:248320].zero_()` stops gradient updates, **but `torch.optim.AdamW` STILL applies decoupled weight decay `p.mul_(1 - lr * weight_decay)` to every row**, silently shrinking Qwen4's original 248,320 English/Chinese embeddings toward zero every step!
   - **Rule**: Always put `embed_tokens` and `lm_head` in a dedicated optimizer param group with **`weight_decay = 0.0`** (also `weight_decay = 0.0` on `bio_engram.table`, `res_gate`, and RMSNorm weights). With `grad[:248320] == 0` AND `weight_decay == 0.0`, AdamW's first/second moments stay identically `0.0` on `[:248320]` — keeping all 248,320 original rows **bit-for-bit identical** across arbitrary steps.
2. **PEFT Wrapping Order Trap**:
   - Calling `get_peft_model(model, lora_cfg)` freezes *all* non-LoRA parameters (including expanded `embed_tokens`, `lm_head`, and `bio_engram`).
   - Do **not** use PEFT `modules_to_save=["embed_tokens", "lm_head"]` — it duplicates the entire `[254080, 2048]` BF16 matrices (+2.08 GB wasted VRAM).
   - **Rule**: Expand embeddings & attach `ple_wrapper` first → call `get_peft_model` → **after** `get_peft_model`, re-enable `requires_grad_(True)` on `embed_tokens.weight`, `lm_head.weight`, and `bio_engram`, attach the `[:248320]` gradient-freeze hooks, and re-assert `text_ple.requires_grad_(False)` + `visual.requires_grad_(False)`.
3. **Subword-Mean Initialization with `0.5×` LM-Head Damping**:
   - New bio rows `[248320:254080]` are initialized from the mean of Qwen4's original subword embeddings (with modality delimiters anchored to `<|vision_start|>`/`<|vision_end|>`/`<|image_pad|>`), scaled by `0.5×` on `lm_head` to prevent initial softmax spikes on newly introduced tokens.

## Verification

- `tests/test_phase0_trainer.py::test_patch_qwen4_ablation_groups_and_base_vocab_invariance` explicitly runs 2 full `AdamW` steps on CUDA BF16 across Groups A, B, and C and asserts `torch.equal(embed_tokens.weight[:248320], orig_emb_base)` and `torch.equal(lm_head.weight[:248320], orig_lm_base)` while confirming `[248320:]` updated.
- Compact delta checkpoints (`save_trainable_delta`) slice and persist **only** `[248320:]` for `embed_tokens` and `lm_head` (~0.6–1.5 GB total instead of 57B).
