"""
Qwen4-35B-A3B Model Surgery & Parameter-Efficient Patching Utilities.

Provides four verified building blocks derived directly from `Qwen4-35B-A3B-FP8`'s actual
checkpoint structure (`layers.1.ple`, untied BF16 `embed_tokens`/`lm_head`, 4-stream HC):
  1. `expand_embeddings_and_lm_head`: Resize `[248320, 2048] -> [254080, 2048]` with
     Subword-Mean initialization (0.5x damped on `lm_head`) + gradient hook freezing `[:248320]`.
  2. `TextEngramBypassAndBioEngram`: Wraps `model.language_model.layers.1.ple` so tokens
     with `input_ids >= 248320` bypass the frozen 20.5B text Engram (zero OOB risk & zero
     text-memory pollution) while simultaneously running our standalone `CanonicalBioEngram`.
  3. `CPUOffloadFP8TextEngram`: Offloads Qwen4's 128 FP8 PLE shards (`~20.48 GB` total!)
     into pinned Host CPU RAM with on-the-fly dequantized lookup (`weight_scale`), keeping
     GPU VRAM free on 24GB/80GB/141GB cards.
  4. `save_trainable_delta` / `load_trainable_delta`: Persist ONLY the ~0.8B-1.1B trainable
     parameters (~1.5-2.2 GB safetensors) instead of saving 57B full checkpoints.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .bio_engram import CanonicalBioEngram
from .tokenizer_bio import TumbleweedBioTokenizer
from .vocab_spec import EXTENDED_VOCAB_SIZE, QWEN4_BASE_VOCAB_SIZE

LOG = logging.getLogger("tumbleweed.qwen4_patch")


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
    Drop-in wrapper around Qwen4's `model.language_model.layers.1.ple` module.

    For any sequence containing mixed text (`< 248320`) and bio (`>= 248320`) tokens:
      1. Sanitizes `input_ids` passed to the frozen text PLE so `id >= 248320` becomes safe
         sentinel `0` (preventing OOB hash / compressed-vocab crashes).
      2. Zeroes the text PLE contribution on all bio positions (`id >= 248320`), ensuring
         bio tokens never receive spurious text-Engram noise.
      3. Runs our standalone `CanonicalBioEngram` on bio positions and sums both deltas.
    """

    def __init__(
        self,
        text_ple: nn.Module,
        bio_engram: CanonicalBioEngram,
        base_vocab_size: int = QWEN4_BASE_VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.text_ple = text_ple
        self.bio_engram = bio_engram
        self.base_vocab_size = base_vocab_size

        # Freeze the entire 20.5B text PLE module
        for p in self.text_ple.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *args: Any,
        doc_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        is_bio = input_ids >= self.base_vocab_size  # [B, T]
        safe_text_ids = torch.where(is_bio, torch.zeros_like(input_ids), input_ids)

        with torch.no_grad():
            text_delta = self.text_ple(hidden_states, safe_text_ids, *args, **kwargs)

        # Zero out text-Engram delta on bio token positions
        if bool(is_bio.any()):
            keep_text = (~is_bio).to(dtype=text_delta.dtype)
            while keep_text.ndim < text_delta.ndim:
                keep_text = keep_text.unsqueeze(-1)
            text_delta = text_delta * keep_text

        bio_delta = self.bio_engram(hidden_states, input_ids, doc_ids=doc_ids)
        return text_delta + bio_delta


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
    def gather_flat_indices(self, flat_indices: torch.Tensor, target_device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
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
    Collect ONLY trainable parameters into a compact state dict (~1.5-2.2 GB instead of 57B).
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
