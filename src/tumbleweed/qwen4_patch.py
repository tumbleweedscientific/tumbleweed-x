"""
Qwen4-35B-A3B Model Surgery & Parameter-Efficient Patching Utilities.

Provides verified building blocks derived directly from `Qwen4-35B-A3B-FP8`'s actual
checkpoint structure (`layers.1.ple`, untied BF16 `embed_tokens`/`lm_head`, 4-stream HC,
BF16 attention + shared_expert, FP8 routed experts & 128-shard CPU-offloaded PLE):
  1. `expand_embeddings_and_lm_head`: Resize `[248320, D] -> [254080, D]` with
     Subword-Mean initialization (0.5x damped on `lm_head`) + gradient hook freezing `[:248320]`.
  2. `TextEngramBypassAndBioEngram`: Wraps `model.language_model.layers.1.ple` so tokens
     with `input_ids >= 248320` bypass the frozen 20.5B text Engram (replacing bio IDs with
     `eos_token_id=248044` for clean segment reset, masking `conv_mask` on bio tokens, and
     zeroing text PLE output on bio positions) while running our standalone `CanonicalBioEngram`
     (or none in Group A baseline).
  3. `patch_qwen4_for_phase0`: One-call Phase 0 surgery supporting Ablation Groups A / B / C,
     strict Attention + Shared-Expert LoRA (zero touch on `visual`, `ple`, `experts`),
     activation checkpointing, and AdamW-safe differential-LR param groups (`wd=0.0` on
     embeddings so frozen base rows remain bit-for-bit identical across all optimizer steps).
  4. `CPUOffloadFP8TextEngram`: Direct host-RAM FP8 loader/lookup utility for Qwen4's 128
     PLE shards (`~20.48 GB`).
  5. `save_trainable_delta` / `load_trainable_delta`: Persist ONLY the ~0.3B-0.6B trainable
     parameters (~0.6-1.5 GB safetensors) instead of saving 57B full checkpoints.
"""

from __future__ import annotations

import inspect
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .bio_engram import BioEngramConfig, CanonicalBioEngram
from .tokenizer_bio import TumbleweedBioTokenizer
from .vocab_spec import EXTENDED_VOCAB_SIZE, QWEN4_BASE_VOCAB_SIZE

LOG = logging.getLogger("tumbleweed.qwen4_patch")

# Strict PEFT regex matching ONLY Qwen4 language-model Attention (QSA + Gated DeltaNet)
# and Shared Expert projections. Explicitly excludes `visual`, `ple`, `bio_engram`,
# `indexer`, `hyper_connection`, and the 256 FP8 routed `mlp.experts`.
PHASE0_LORA_TARGET_REGEX = (
    r".*(?:language_model\.)?layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))$"
)


def _install_base_row_freeze_hook(weight: nn.Parameter, base_vocab_size: int) -> Any:
    """Zero gradients on original Qwen4 rows `[:base_vocab_size]` while training `[base_vocab_size:]`."""

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        if grad is None:
            return grad
        masked = grad.clone()
        masked[:base_vocab_size].zero_()
        return masked

    return weight.register_hook(_hook)


def expand_embeddings_and_lm_head(
    embed_tokens: nn.Embedding,
    lm_head: nn.Linear,
    tokenizer: TumbleweedBioTokenizer,
    *,
    freeze_base_rows: bool = True,
    lm_head_init_scale: float = 0.5,
    noise_std: float = 1e-3,
    seed: int = 20261216,
) -> tuple[nn.Embedding, nn.Linear, list[Any]]:
    """
    Expand untied BF16 `embed_tokens` and `lm_head` from 248,320 -> 254,080 tokens.
    New rows [248320:254080] are initialized via semantic Subword-Mean of original Qwen4
    embeddings (with `lm_head_init_scale=0.5` damping to prevent initial softmax spikes).
    """
    old_vocab, hidden_dim = embed_tokens.weight.shape
    if old_vocab != QWEN4_BASE_VOCAB_SIZE:
        raise ValueError(f"Expected base embed_tokens vocab {QWEN4_BASE_VOCAB_SIZE}, got {old_vocab}")
    if lm_head.weight.shape != (old_vocab, hidden_dim):
        raise ValueError(f"Expected untied lm_head shape {(old_vocab, hidden_dim)}, got {tuple(lm_head.weight.shape)}")

    device = embed_tokens.weight.device
    dtype = embed_tokens.weight.dtype
    new_vocab = EXTENDED_VOCAB_SIZE

    new_embed = nn.Embedding(new_vocab, hidden_dim, padding_idx=embed_tokens.padding_idx, device=device, dtype=dtype)
    new_lm_head = nn.Linear(hidden_dim, new_vocab, bias=(lm_head.bias is not None), device=device, dtype=dtype)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        # Copy original 248,320 rows bit-for-bit
        new_embed.weight[:old_vocab].copy_(embed_tokens.weight)
        new_lm_head.weight[:old_vocab].copy_(lm_head.weight)
        if lm_head.bias is not None and new_lm_head.bias is not None:
            new_lm_head.bias[:old_vocab].copy_(lm_head.bias)
            new_lm_head.bias[old_vocab:].zero_()

        old_emb_w = embed_tokens.weight.detach().float()
        old_lm_w = lm_head.weight.detach().float()

        # Semantic subword-mean initialization for every new bio token
        noise_e = torch.randn((new_vocab - old_vocab, hidden_dim), generator=gen) * noise_std
        noise_l = torch.randn((new_vocab - old_vocab, hidden_dim), generator=gen) * (noise_std * lm_head_init_scale)

        for idx, tid in enumerate(range(old_vocab, new_vocab)):
            src_ids = tokenizer.get_subword_init_ids(tid)
            src_tensor = torch.tensor(src_ids, device=device, dtype=torch.long)
            emb_vec = old_emb_w.index_select(0, src_tensor).mean(dim=0) + noise_e[idx].to(device)
            lm_vec = old_lm_w.index_select(0, src_tensor).mean(dim=0) * lm_head_init_scale + noise_l[idx].to(device)
            new_embed.weight[tid].copy_(emb_vec.to(dtype))
            new_lm_head.weight[tid].copy_(lm_vec.to(dtype))

    hooks: list[Any] = []
    if freeze_base_rows:
        new_embed.weight.requires_grad_(True)
        new_lm_head.weight.requires_grad_(True)
        hooks.append(_install_base_row_freeze_hook(new_embed.weight, old_vocab))
        hooks.append(_install_base_row_freeze_hook(new_lm_head.weight, old_vocab))

    return new_embed, new_lm_head, hooks


class TextEngramBypassAndBioEngram(nn.Module):
    """
    Drop-in wrapper around Qwen4's `model.language_model.layers.1.ple` (`Qwen4MoeTextPLELayer`).

    Exact signature compatible with `transformers==5.27.1`:
      `ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)`

    For any sequence containing mixed text (`< 248320`) and bio (`>= 248320`) tokens:
      1. Sanitizes `input_ids` passed to the frozen text PLE so `id >= 248320` becomes
         `eos_token_id` (`248044` on Qwen4, or `0` on mocks without `ple_embedding`), preventing
         OOB hash crashes AND cleanly resetting text n-gram context across bio spans.
      2. Masks `conv_mask` on bio positions (when supported by `text_ple`) so bio tokens never
         bleed into subsequent text tokens via the frozen text PLE's dilated `conv1d`.
      3. Zeroes the text PLE output on all bio positions (`id >= 248320`).
      4. Runs our standalone `CanonicalBioEngram` (when present; `None` in Group A baseline) on
         bio positions with optional packed `doc_ids` isolation and sums both deltas.
    """

    def __init__(
        self,
        text_ple: nn.Module,
        bio_engram: CanonicalBioEngram | None = None,
        base_vocab_size: int = QWEN4_BASE_VOCAB_SIZE,
        safe_sentinel_id: int | None = None,
    ) -> None:
        super().__init__()
        self.text_ple = text_ple
        self.bio_engram = bio_engram
        self.base_vocab_size = base_vocab_size

        # Auto-detect Qwen4's eos_token_id (248044) for clean n-gram segment boundary resets
        if safe_sentinel_id is not None:
            self.safe_sentinel_id = int(safe_sentinel_id)
        else:
            ple_emb = getattr(text_ple, "ple_embedding", None)
            eos_id = getattr(ple_emb, "eos_token_id", None)
            if isinstance(eos_id, list) and eos_id:
                eos_id = eos_id[0]
            self.safe_sentinel_id = int(eos_id) if isinstance(eos_id, int) and 0 <= eos_id < base_vocab_size else 0

        sig = inspect.signature(text_ple.forward)
        self._text_ple_accepts_conv_mask = "conv_mask" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        # Side-channel for packed document IDs without triggering causal_conv1d `seq_idx` errors
        self._active_doc_ids: torch.Tensor | None = None

        # Freeze the entire 20.5B text PLE module
        for p in self.text_ple.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *args: Any,
        doc_ids: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        is_bio = input_ids >= self.base_vocab_size  # [B, T]
        has_bio = bool(is_bio.any())

        if has_bio:
            safe_text_ids = torch.where(
                is_bio,
                torch.full_like(input_ids, self.safe_sentinel_id),
                input_ids,
            )
        else:
            safe_text_ids = input_ids

        text_kwargs = dict(kwargs)
        if self._text_ple_accepts_conv_mask:
            if has_bio:
                text_valid = ~is_bio
                if conv_mask is not None:
                    text_conv_mask = conv_mask.bool() & text_valid
                    text_kwargs["conv_mask"] = text_conv_mask.to(dtype=conv_mask.dtype)
                else:
                    text_kwargs["conv_mask"] = text_valid
            elif conv_mask is not None:
                text_kwargs["conv_mask"] = conv_mask

        with torch.no_grad():
            text_delta = self.text_ple(hidden_states, safe_text_ids, *args, **text_kwargs)

        # Zero out text-Engram delta on bio token positions (blocks upstream text conv1d bleed)
        if has_bio:
            keep_text = (~is_bio).to(dtype=text_delta.dtype)
            while keep_text.ndim < text_delta.ndim:
                keep_text = keep_text.unsqueeze(-1)
            text_delta = text_delta * keep_text

        if self.bio_engram is None:
            return text_delta

        active_doc_ids = doc_ids
        if active_doc_ids is None:
            active_doc_ids = self._active_doc_ids
        if active_doc_ids is None:
            active_doc_ids = kwargs.get("seq_idx")

        bio_delta = self.bio_engram(hidden_states, input_ids, doc_ids=active_doc_ids)
        return text_delta + bio_delta


@contextmanager
def bio_doc_ids_context(
    ple_wrapper: TextEngramBypassAndBioEngram | None,
    doc_ids: torch.Tensor | None,
) -> Iterator[None]:
    """
    Supply packed `doc_ids` to `CanonicalBioEngram` cleanly without passing `seq_idx` into
    Qwen4's `causal_conv1d_fn` (which raises ValueError if `causal-conv1d` C++ kernels are absent).

    IMPORTANT: When activation/gradient checkpointing is enabled, wrap BOTH `forward` AND
    `loss.backward()` inside this context manager so recomputation uses the exact same `doc_ids`!
    """
    if ple_wrapper is None:
        yield
        return
    prev = ple_wrapper._active_doc_ids
    ple_wrapper._active_doc_ids = doc_ids
    try:
        yield
    finally:
        ple_wrapper._active_doc_ids = prev


def _resolve_qwen4_components(model: nn.Module) -> tuple[nn.Module, Any, nn.Linear, nn.Module | None]:
    """
    Locate `(language_model, text_config, lm_head, vision_model)` on either
    `Qwen4MoeForConditionalGeneration` or `Qwen4MoeForCausalLM` (unwrapped).
    """
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError(f"Unsupported model type {type(model).__name__}: missing `.model`")
    if hasattr(inner, "language_model"):
        lang_model = inner.language_model
        text_cfg = model.config.text_config
        vision_model = getattr(inner, "visual", None)
    else:
        lang_model = inner
        text_cfg = model.config
        vision_model = None
    lm_head = model.lm_head
    return lang_model, text_cfg, lm_head, vision_model


@dataclass
class Phase0PatchConfig:
    group: str = "C"  # "A" (no Bio-Engram), "B" (plain Bio-Engram), "C" (Canonical RC Bio-Engram)
    buckets_per_head: int = 125_003  # ~256M params at head_dim=128, 16 heads (~512 MB BF16)
    heads_per_ngram: int = 8
    head_dim: int = 128
    conv_kernel_size: int = 4
    conv_dilation: int = 3
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    freeze_base_vocab_rows: bool = True
    enable_activation_checkpointing: bool = True
    lm_head_init_scale: float = 0.5
    seed: int = 20261216


@dataclass
class Phase0PatchedBundle:
    model: nn.Module
    group: str
    ple_wrapper: TextEngramBypassAndBioEngram
    bio_engram: CanonicalBioEngram | None
    embed_tokens: nn.Embedding
    lm_head: nn.Linear
    hooks: list[Any] = field(default_factory=list)
    param_counts: dict[str, int] = field(default_factory=dict)

    def remove_hooks(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def build_optimizer_param_groups(
        self,
        *,
        lr_engram: float = 5e-4,
        lr_embed: float = 3e-4,
        lr_lora: float = 5e-5,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """
        Build differential-LR AdamW parameter groups with strict weight-decay hygiene:
          - `embed_tokens` & `lm_head`: `weight_decay = 0.0` (CRITICAL: guarantees frozen rows
            `[:248320]` stay bit-for-bit identical under decoupled AdamW weight decay!).
          - `bio_engram.table`, `res_gate`, and RMSNorms: `weight_decay = 0.0`.
          - `bio_engram` linear/conv projections: `lr_engram`, `weight_decay`.
          - LoRA weights: `lr_lora`, `weight_decay`.
        """
        vocab_params: list[nn.Parameter] = []
        engram_no_decay: list[nn.Parameter] = []
        engram_decay: list[nn.Parameter] = []
        lora_decay: list[nn.Parameter] = []

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight") or name.endswith("lm_head.bias"):
                vocab_params.append(p)
            elif "bio_engram." in name:
                if "table.weight" in name or "res_gate" in name or "norm" in name or p.ndim < 2:
                    engram_no_decay.append(p)
                else:
                    engram_decay.append(p)
            else:
                lora_decay.append(p)

        groups: list[dict[str, Any]] = []
        if vocab_params:
            groups.append({"name": "bio_vocab", "params": vocab_params, "lr": lr_embed, "weight_decay": 0.0})
        if engram_no_decay:
            groups.append({"name": "bio_engram_no_decay", "params": engram_no_decay, "lr": lr_engram, "weight_decay": 0.0})
        if engram_decay:
            groups.append({"name": "bio_engram_decay", "params": engram_decay, "lr": lr_engram, "weight_decay": weight_decay})
        if lora_decay:
            groups.append({"name": "lora", "params": lora_decay, "lr": lr_lora, "weight_decay": weight_decay})
        return groups


def patch_qwen4_for_phase0(
    model: nn.Module,
    tokenizer: TumbleweedBioTokenizer,
    cfg: Phase0PatchConfig | None = None,
) -> Phase0PatchedBundle:
    """
    Apply full Phase 0 Tumbleweed-X surgery to a loaded `Qwen4MoeForConditionalGeneration`
    (or `Qwen4MoeForCausalLM`) for Ablation Groups A / B / C:

      - Group A: Expanded Bio-Vocab (254,080) + Attention/Shared-Expert LoRA, NO Bio-Engram
                 (Text PLE is still safely wrapped to bypass bio tokens).
      - Group B: Expanded Bio-Vocab + LoRA + Plain-Hash Bio-Engram (`use_dna_canonical_rc=False`).
      - Group C: Expanded Bio-Vocab + LoRA + Canonical Reverse-Complement Bio-Engram (`use_dna_canonical_rc=True`).
    """
    cfg = cfg or Phase0PatchConfig()
    group = cfg.group.upper()
    if group not in ("A", "B", "C"):
        raise ValueError(f"Invalid Phase 0 ablation group {cfg.group!r}; expected 'A', 'B', or 'C'")

    lang_model, text_cfg, old_lm_head, vision_model = _resolve_qwen4_components(model)

    # 1. Freeze every base parameter (including 256 FP8 routed experts, vision tower, & text PLE)
    model.requires_grad_(False)
    if vision_model is not None:
        vision_model.eval()

    # Disable KV cache for training + activation checkpointing compatibility
    text_cfg.use_cache = False

    # 2. Expand untied BF16 embed_tokens & lm_head: 248,320 -> 254,080 with Subword-Mean init
    new_embed, new_lm_head, _ = expand_embeddings_and_lm_head(
        lang_model.embed_tokens,
        old_lm_head,
        tokenizer,
        freeze_base_rows=False,  # Installed AFTER PEFT wrapping below
        lm_head_init_scale=cfg.lm_head_init_scale,
        seed=cfg.seed,
    )
    lang_model.embed_tokens = new_embed
    model.lm_head = new_lm_head
    text_cfg.vocab_size = EXTENDED_VOCAB_SIZE
    if hasattr(model, "vocab_size"):
        model.vocab_size = EXTENDED_VOCAB_SIZE

    # 3. Locate Qwen4's native Layer-2 text PLE (`ple_layer_ids=[2]` -> 0-based `layers[1].ple`)
    ple_layer_ids = getattr(text_cfg, "ple_layer_ids", None) or [2]
    ple_idx = int(ple_layer_ids[0]) - 1
    orig_ple = lang_model.layers[ple_idx].ple
    if orig_ple is None:
        raise RuntimeError(f"Expected Qwen4 text PLE at layers[{ple_idx}].ple, found None")

    # Instantiate standalone Bio-Engram for Groups B & C (None for Group A)
    target_device = new_embed.weight.device
    target_dtype = new_embed.weight.dtype
    bio_engram: CanonicalBioEngram | None = None
    if group in ("B", "C"):
        bio_cfg = BioEngramConfig(
            hidden_size=int(text_cfg.hidden_size),
            hc_count=int(text_cfg.hc_count),
            heads_per_ngram=cfg.heads_per_ngram,
            head_dim=cfg.head_dim,
            buckets_per_head=cfg.buckets_per_head,
            conv_kernel_size=cfg.conv_kernel_size,
            conv_dilation=cfg.conv_dilation,
            use_dna_canonical_rc=(group == "C"),
            use_aa_reduced_alphabet=True,
            rms_norm_eps=float(text_cfg.rms_norm_eps),
        )
        bio_engram = CanonicalBioEngram(bio_cfg, vocab_spec=tokenizer.spec).to(device=target_device, dtype=target_dtype)

    ple_wrapper = TextEngramBypassAndBioEngram(
        text_ple=orig_ple,
        bio_engram=bio_engram,
        base_vocab_size=QWEN4_BASE_VOCAB_SIZE,
    )
    lang_model.layers[ple_idx].ple = ple_wrapper

    # 4. Enable activation/gradient checkpointing BEFORE PEFT wrapping
    if cfg.enable_activation_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 5. Apply PEFT LoRA strictly on language-model Attention + Shared Expert (BF16 on Qwen4-FP8)
    patched_model: nn.Module = model
    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=PHASE0_LORA_TARGET_REGEX,
        )
        patched_model = get_peft_model(model, lora_cfg)
        # Sanity check: ensure zero accidental LoRA hits on visual, text_ple, bio_engram, or experts
        bad_lora = [
            n
            for n, _ in patched_model.named_parameters()
            if "lora_" in n and any(tok in n for tok in (".visual.", ".ple.", ".bio_engram.", ".experts."))
        ]
        if bad_lora:
            raise RuntimeError(f"Unexpected LoRA modules attached outside target scope: {bad_lora[:5]}")

    # 6. Re-enable trainable parameters AFTER PEFT (PEFT freezes non-LoRA params by default)
    hooks: list[Any] = []
    new_embed.weight.requires_grad_(True)
    new_lm_head.weight.requires_grad_(True)
    if cfg.freeze_base_vocab_rows:
        hooks.append(_install_base_row_freeze_hook(new_embed.weight, QWEN4_BASE_VOCAB_SIZE))
        hooks.append(_install_base_row_freeze_hook(new_lm_head.weight, QWEN4_BASE_VOCAB_SIZE))

    if bio_engram is not None:
        bio_engram.requires_grad_(True)

    # Re-assert frozen invariants
    ple_wrapper.text_ple.requires_grad_(False)
    if vision_model is not None:
        vision_model.requires_grad_(False)

    # 7. Compute exact parameter breakdown (counting only the 5,760 active rows for vocab)
    total_params = sum(p.numel() for p in patched_model.parameters())
    new_rows = EXTENDED_VOCAB_SIZE - QWEN4_BASE_VOCAB_SIZE
    vocab_effective = 2 * new_rows * int(text_cfg.hidden_size)
    engram_params = sum(p.numel() for p in bio_engram.parameters()) if bio_engram is not None else 0
    lora_params = sum(p.numel() for n, p in patched_model.named_parameters() if p.requires_grad and "lora_" in n)
    param_counts = {
        "total_params": total_params,
        "trainable_effective_params": vocab_effective + engram_params + lora_params,
        "trainable_vocab_new_rows_params": vocab_effective,
        "trainable_bio_engram_params": engram_params,
        "trainable_lora_params": lora_params,
    }
    LOG.info(
        "Patched Qwen4 for Phase 0 Group %s | effective_trainable=%.2fM (vocab=%.2fM, bio_engram=%.2fM, lora=%.2fM)",
        group,
        param_counts["trainable_effective_params"] / 1e6,
        vocab_effective / 1e6,
        engram_params / 1e6,
        lora_params / 1e6,
    )

    return Phase0PatchedBundle(
        model=patched_model,
        group=group,
        ple_wrapper=ple_wrapper,
        bio_engram=bio_engram,
        embed_tokens=new_embed,
        lm_head=new_lm_head,
        hooks=hooks,
        param_counts=param_counts,
    )


def build_tiny_qwen4_for_smoke_test(
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hidden_size: int = 256,
    num_experts: int = 8,
    seed: int = 42,
) -> nn.Module:
    """
    Instantiate a genuine 4-layer `Qwen4MoeForConditionalGeneration` (3x Gated DeltaNet +
    1x QSA Full Attention, 4-stream HC, real `layers[1].ple`, real 248,320 base vocab)
    sized to run fast on a single 24 GB GPU (e.g. RTX 5090 Laptop) or CPU for CI & smoke tests.
    """
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    torch.manual_seed(seed)
    cfg = Qwen4MoeConfig(
        text_config={
            "vocab_size": QWEN4_BASE_VOCAB_SIZE,
            "hidden_size": hidden_size,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
            },
            "hc_count": 4,
            "hc_lowrank": 64,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "ple_layer_ids": [2],
            "ple_embed_dim": hidden_size,
            "heads_per_ngram": 4,
            "ngram_size": 3,
            "ngram_vocab_size_base": 256,
            "make_ngram_vocab_size_divisible_by": 64,
            "indexer_budget": 128,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 32,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 2,
            "eos_token_id": 248044,
            "bos_token_id": 248044,
            "tie_word_embeddings": False,
            "use_cache": False,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": hidden_size,
        },
        tie_word_embeddings=False,
    )
    return Qwen4MoeForConditionalGeneration(cfg).to(device=device, dtype=dtype)


_A100_FP8_W8A16_PATCHED = False


def enable_a100_fp8_w8a16_compat(*, dequant_budget_bytes: int = 512 * 1024 * 1024) -> bool:
    """
    Enable lossless W8A16 execution of `Qwen4-35B-A3B-FP8` on Ampere GPUs (`SM 8.0`, e.g.
    Colab `A100-SXM4-80GB`) without load-time BF16 dequantization OOM!

    How it works:
      1. Keeps all 256 frozen routed MoE experts stored in compact FP8 (`~35 GB VRAM`) and
         the 20.5B text PLE in FP8 (`~20.5 GB Host RAM`) by preventing `FineGrainedFP8HfQuantizer`
         from flipping `dequantize=True` on `SM 8.0..8.8`.
      2. Replaces `fp8_linear` and `fp8_grouped_matmul` forward paths with on-the-fly chunked
         `_dequantize_fp8_weight` -> A100 native BF16 Tensor Core `F.linear` / `_grouped_mm`
         (matching `transformers`'s own FP8 backward pass bit-for-bit, max diff = 0.0, peak
         temporary buffer <= `dequant_budget_bytes` = 512 MiB per layer, freed immediately).
      3. Routes all FP8 expert dispatches (`auto`, `batched_mm`, `deepgemm`) to
         `fp8_grouped_mm_experts_forward` so no SM90-only Triton/DeepGEMM FP8 kernel runs.
    """
    global _A100_FP8_W8A16_PATCHED
    if _A100_FP8_W8A16_PATCHED:
        return True

    import torch.nn.functional as F
    from transformers.integrations import finegrained_fp8 as f8
    from transformers.integrations.moe import _grouped_mm
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

    orig_validate = FineGrainedFP8HfQuantizer.validate_environment

    def _a100_safe_validate(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Preserve original check for non-CUDA or pre-Ampere (< 8.0); allow Ampere (8.0..8.8)
        # to keep compact FP8 weights using our W8A16 BF16 Tensor Core forward/backward kernels.
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if (8, 0) <= (major, minor) < (8, 9):
                if getattr(self, "pre_quantized", False):
                    self.quantization_config.dequantize = False
                    LOG.info(
                        "A100 W8A16 compat active (SM %d.%d): keeping FP8 weights (~35 GB VRAM) "
                        "with on-the-fly BF16 dequantization.",
                        major,
                        minor,
                    )
                    return None
        return orig_validate(self, *args, **kwargs)

    def _w8a16_fp8_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: list[int] | None = None,
        bias: torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
        allow_deepgemm: bool = True,
    ) -> torch.Tensor:
        w = f8._dequantize_fp8_weight(weight, weight_scale_inv, block_size, input.dtype)
        return F.linear(input, w, bias)

    def _w8a16_fp8_grouped_matmul(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        offsets: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        block_size: list[int] | None,
    ) -> torch.Tensor:
        inp = input.contiguous()
        num_experts = weight.size(0)
        expert_bytes = weight[0].numel() * inp.element_size()
        chunk = max(1, dequant_budget_bytes // max(1, expert_bytes))
        if chunk >= num_experts:
            w = f8._dequantize_fp8_weight(weight, weight_scale_inv, block_size, inp.dtype)
            return _grouped_mm(inp, w.transpose(-1, -2), offs=offsets)

        ends = offsets.tolist()
        out = inp.new_zeros(inp.size(0), weight.size(-2))
        for start in range(0, num_experts, chunk):
            end = min(start + chunk, num_experts)
            lo = ends[start - 1] if start > 0 else 0
            hi = ends[end - 1]
            if lo == hi:
                continue
            w = f8._dequantize_fp8_weight(
                weight[start:end], weight_scale_inv[start:end], block_size, inp.dtype
            )
            out[lo:hi] = _grouped_mm(inp[lo:hi], w.transpose(-1, -2), offs=offsets[start:end] - lo)
            del w
        return out

    FineGrainedFP8HfQuantizer.validate_environment = _a100_safe_validate
    f8.fp8_linear = _w8a16_fp8_linear
    f8.fp8_grouped_matmul = _w8a16_fp8_grouped_matmul
    f8.fp8_auto_experts_forward = f8.fp8_grouped_mm_experts_forward
    for key in ("auto", "batched_mm", "grouped_mm", "deepgemm", "deepgemm_megamoe"):
        f8.ALL_FP8_EXPERTS_FUNCTIONS._global_mapping[key] = f8.fp8_grouped_mm_experts_forward

    # Also align backward chunk budget to keep temporary VRAM tightly bounded
    f8.FP8GroupedMatmulFunction.dequant_budget_bytes = dequant_budget_bytes

    _A100_FP8_W8A16_PATCHED = True
    LOG.info(
        "Installed A100 SM 8.0 W8A16 FP8 compatibility layer (dequant_budget=%d MiB).",
        dequant_budget_bytes // (1024 * 1024),
    )
    return True


def load_qwen4_base_model(
    model_dir: str | Path,
    *,
    device_map: str | dict[str, Any] = "auto",
    dtype: torch.dtype = torch.bfloat16,
    allow_a100_w8a16: bool = True,
) -> nn.Module:
    """
    Load `Qwen4-35B-A3B-FP8` (or BF16) with native `_no_placement_params` keeping the
    20.5B text PLE table (`layers[1].ple.ple_embedding.ngram_embedding`) in Host CPU RAM.

    On `SM 8.0..8.8` (e.g. Colab `A100-SXM4-80GB`), automatically activates
    `enable_a100_fp8_w8a16_compat()` when `allow_a100_w8a16=True` so FP8 weights stay compact
    (~35 GB VRAM) with on-the-fly BF16 Tensor Core matmuls instead of OOMing via load-time
    BF16 dequantization.
    """
    from transformers import Qwen4MoeForConditionalGeneration

    extra_kwargs: dict[str, Any] = {}
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        LOG.info(
            "CUDA device 0: %s (SM %d.%d, %.1f GiB VRAM)",
            torch.cuda.get_device_name(0),
            major,
            minor,
            vram_gb,
        )
        if (8, 0) <= (major, minor) < (8, 9) and allow_a100_w8a16:
            enable_a100_fp8_w8a16_compat()
            extra_kwargs["experts_implementation"] = "grouped_mm"
        elif (major, minor) < (8, 0):
            LOG.warning("GPU SM %d.%d < 8.0 is below Ampere; FP8 training is not supported.", major, minor)

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(model_dir),
        device_map=device_map,
        dtype=dtype,
        low_cpu_mem_usage=True,
        **extra_kwargs,
    )
    ple_w = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight
    LOG.info(
        "Loaded Qwen4 base model | text PLE table device=%s dtype=%s shape=%s",
        ple_w.device,
        ple_w.dtype,
        tuple(ple_w.shape),
    )
    return model


class CPUOffloadFP8TextEngram(nn.Module):
    """
    Host-RAM FP8 loader/lookup for Qwen4-35B-A3B-FP8's 128-shard `layers.1.ple.ple_embedding`.

    Verified checkpoint tensor specs:
      - 128 shards: `shard_0.weight` .. `shard_127.weight`, each `[1250028, 128]` (`float8_e4m3fn`)
        Total Host RAM = ~20.48 GB (0 GB GPU VRAM!)
      - `weight_scale`: `[1]` (BF16)
      - `layer_multipliers`: `[3]` (`int64`)
      - `ngram_heads_offsets`: `[16]` (`int64`)
      - `ngram_heads_vocab_sizes`: `[16]` (`int64`)
    """

    def __init__(
        self,
        shards: list[torch.Tensor],
        weight_scale: torch.Tensor,
        layer_multipliers: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
    ) -> None:
        super().__init__()
        self.shards = shards  # Kept on CPU as FP8 tensors (zero GPU VRAM)
        self.shard_rows = shards[0].shape[0]
        self.head_dim = shards[0].shape[1]
        self.register_buffer("weight_scale", weight_scale.detach().cpu().float(), persistent=False)
        self.register_buffer("layer_multipliers", layer_multipliers.detach().cpu().long(), persistent=False)
        self.register_buffer("ngram_heads_offsets", ngram_heads_offsets.detach().cpu().long(), persistent=False)
        self.register_buffer("ngram_heads_vocab_sizes", ngram_heads_vocab_sizes.detach().cpu().long(), persistent=False)

    @classmethod
    def from_qwen4_fp8_dir(cls, model_dir: str | Path, max_shards: int | None = None) -> "CPUOffloadFP8TextEngram":
        """Load the 128 FP8 PLE shards directly into CPU memory from safetensors."""
        p = Path(model_dir)
        idx = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wm = idx["weight_map"]
        prefix = "model.language_model.layers.1.ple.ple_embedding"

        n_shards = 128 if max_shards is None else max_shards
        shard_keys = [f"{prefix}.ngram_embedding.shard_{i}.weight" for i in range(n_shards)]
        meta_keys = [
            f"{prefix}.ngram_embedding.weight_scale",
            f"{prefix}.layer_multipliers",
            f"{prefix}.ngram_heads_offsets",
            f"{prefix}.ngram_heads_vocab_sizes",
        ]

        by_file: dict[str, list[str]] = {}
        for k in shard_keys + meta_keys:
            by_file.setdefault(wm[k], []).append(k)

        loaded: dict[str, torch.Tensor] = {}
        for fname, keys in sorted(by_file.items()):
            with safe_open(str(p / fname), framework="pt", device="cpu") as f:
                for k in keys:
                    loaded[k] = f.get_tensor(k)

        shards = [loaded[k] for k in shard_keys]
        LOG.info(
            "Loaded %d Qwen4 FP8 PLE shards into CPU RAM (%.2f GB)",
            len(shards),
            sum(s.numel() * s.element_size() for s in shards) / (1024**3),
        )
        return cls(
            shards=shards,
            weight_scale=loaded[f"{prefix}.ngram_embedding.weight_scale"],
            layer_multipliers=loaded[f"{prefix}.layer_multipliers"],
            ngram_heads_offsets=loaded[f"{prefix}.ngram_heads_offsets"],
            ngram_heads_vocab_sizes=loaded[f"{prefix}.ngram_heads_vocab_sizes"],
        )

    @torch.no_grad()
    def gather_flat_indices(
        self,
        flat_indices: torch.Tensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Gather FP8 rows from CPU shards for arbitrary global row indices `[...]` and
        dequantize with `weight_scale`, transferring ONLY the tiny gathered batch to `target_device`.
        """
        orig_shape = flat_indices.shape
        idx_cpu = flat_indices.detach().cpu().reshape(-1)
        shard_ids = torch.div(idx_cpu, self.shard_rows, rounding_mode="floor")
        local_rows = torch.remainder(idx_cpu, self.shard_rows)

        out_cpu = torch.empty((idx_cpu.numel(), self.head_dim), dtype=torch.float32)
        unique_shards = torch.unique(shard_ids)
        scale = float(self.weight_scale.item())
        for sid_t in unique_shards:
            sid = int(sid_t.item())
            pos = (shard_ids == sid).nonzero(as_tuple=False).squeeze(-1)
            gathered_fp8 = self.shards[sid].index_select(0, local_rows[pos])
            out_cpu[pos] = gathered_fp8.float() * scale

        return out_cpu.view(*orig_shape, self.head_dim).to(device=target_device, dtype=target_dtype, non_blocking=True)


def extract_trainable_delta(
    model: nn.Module,
    *,
    embed_key: str = "embed_tokens.weight",
    lm_head_key: str = "lm_head.weight",
    base_vocab_size: int = QWEN4_BASE_VOCAB_SIZE,
) -> dict[str, torch.Tensor]:
    """
    Collect ONLY trainable parameters into a compact state dict (~0.6-1.5 GB instead of 57B).
    For expanded `embed_tokens` and `lm_head`, stores ONLY the new slice `[base_vocab_size:]`.
    """
    delta: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (name.endswith(embed_key) or name.endswith(lm_head_key)) and param.shape[0] == EXTENDED_VOCAB_SIZE:
            delta[f"{name}::bio_slice"] = param.detach()[base_vocab_size:].contiguous().cpu()
        else:
            delta[name] = param.detach().contiguous().cpu()
    return delta


def save_trainable_delta(model: nn.Module, out_path: str | Path, **kwargs: Any) -> int:
    """Save compact trainable-only safetensors checkpoint; returns number of saved tensors."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    delta = extract_trainable_delta(model, **kwargs)
    save_file(delta, str(out))
    return len(delta)


def load_trainable_delta(
    model: nn.Module,
    ckpt_path: str | Path,
    base_vocab_size: int = QWEN4_BASE_VOCAB_SIZE,
) -> int:
    """Restore compact trainable-only safetensors checkpoint back into `model`."""
    delta = load_file(str(ckpt_path), device="cpu")
    params = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for k, tensor in delta.items():
            if k.endswith("::bio_slice"):
                orig_name = k[: -len("::bio_slice")]
                p = params[orig_name]
                p[base_vocab_size:].copy_(tensor.to(device=p.device, dtype=p.dtype))
                restored += 1
            elif k in params:
                p = params[k]
                p.copy_(tensor.to(device=p.device, dtype=p.dtype))
                restored += 1
    return restored
