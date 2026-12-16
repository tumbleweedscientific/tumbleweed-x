"""
Unified Omni-Bio Perception Head Projectors (DNA / AA / Small Molecule -> Qwen4 hidden space).

Design principles:
- Fixed soft-token budget via lightweight Perceiver Resampler (cross-attention from learnable
  latent queries to variable-length frozen encoder embeddings) so a 10kb DNA locus or 1,000-aa
  protein compresses cleanly into 64-128 soft tokens.
- Per-modality independent RMSNorm + learnable scalar scale calibrated to Qwen4's native
  `embed_tokens` L2 norm, preventing any single encoder's variance from drowning text attention.
- Scatter injection directly onto `<|dna_pad|>` (248324), `<|aa_pad|>` (248329), and
  `<|mol_pad|>` (248334) token slots — exact mirror of Qwen4's `<|image_pad|>` (248056).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bio_engram import RMSNorm
from .vocab_spec import AA_PAD_ID, DNA_PAD_ID, MOL_PAD_ID


@dataclass
class ModalityProjectorConfig:
    in_dim: int
    out_dim: int = 2048  # Qwen4-35B-A3B hidden_size
    num_latents: int = 64
    num_heads: int = 8
    num_layers: int = 2
    init_scale: float = 0.05  # Matches typical Qwen4 token embedding RMS norm


class PerceiverBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, bias=False)
        self.norm_mlp = RMSNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, dim, bias=False),
        )

    def forward(
        self,
        latents: torch.Tensor,
        context: torch.Tensor,
        context_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(latents)
        kv = self.norm_kv(context)
        attn_out, _ = self.cross_attn(
            q, kv, kv, key_padding_mask=context_key_padding_mask, need_weights=False
        )
        latents = latents + attn_out
        latents = latents + self.mlp(self.norm_mlp(latents))
        return latents


class PerceiverBioProjector(nn.Module):
    """Compress variable-length frozen bio encoder outputs `[N, L, in_dim]` -> `[N, num_latents, out_dim]`."""

    def __init__(self, cfg: ModalityProjectorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.in_dim, cfg.out_dim, bias=False)
        self.latents = nn.Parameter(torch.randn(1, cfg.num_latents, cfg.out_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [PerceiverBlock(cfg.out_dim, cfg.num_heads) for _ in range(cfg.num_layers)]
        )
        self.out_norm = RMSNorm(cfg.out_dim)
        self.out_scale = nn.Parameter(torch.tensor(cfg.init_scale, dtype=torch.float32))

    def forward(
        self,
        encoder_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            encoder_hidden: `[N, L, in_dim]` frozen encoder representations.
            attention_mask: optional `[N, L]` bool/int mask where `1`/`True` = valid token, `0`/`False` = pad.
        Returns:
            `[N, num_latents, out_dim]` projected soft embeddings aligned to Qwen4 residual scale.
        """
        N = encoder_hidden.shape[0]
        ctx = self.in_proj(encoder_hidden)
        lat = self.latents.expand(N, -1, -1).to(dtype=ctx.dtype)
        key_pad_mask = (~attention_mask.bool()) if attention_mask is not None else None
        for blk in self.blocks:
            lat = blk(lat, ctx, context_key_padding_mask=key_pad_mask)
        return self.out_norm(lat) * self.out_scale.to(dtype=lat.dtype)


class OmniBioProjectors(nn.Module):
    """
    Container holding the three modality perception heads:
      - DNA: Nucleotide Transformer v2 500M (`in_dim=1024`) or Evo 2 1B (`in_dim=1920`) -> 64 latents
      - AA : ESMC-600M (`in_dim=1152`) or ESM3-open (`in_dim=1536`) -> 64 latents
      - Mol: Uni-Mol (`in_dim=512`) -> 16 latents
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        dna_in_dim: int = 1024,
        aa_in_dim: int = 1152,
        mol_in_dim: int = 512,
        dna_latents: int = 64,
        aa_latents: int = 64,
        mol_latents: int = 16,
        num_heads: int = 8,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.dna_proj = PerceiverBioProjector(
            ModalityProjectorConfig(dna_in_dim, hidden_size, dna_latents, num_heads, num_layers)
        )
        self.aa_proj = PerceiverBioProjector(
            ModalityProjectorConfig(aa_in_dim, hidden_size, aa_latents, num_heads, num_layers)
        )
        self.mol_proj = PerceiverBioProjector(
            ModalityProjectorConfig(mol_in_dim, hidden_size, mol_latents, num_heads, num_layers)
        )

    @staticmethod
    def _scatter_modality(
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        pad_token_id: int,
        projected: torch.Tensor,
    ) -> torch.Tensor:
        """Replace all `input_ids == pad_token_id` positions in `inputs_embeds` with `projected`."""
        mask = input_ids == pad_token_id  # [B, T]
        n_slots = int(mask.sum().item())
        flat_proj = projected.reshape(-1, inputs_embeds.shape[-1]).to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        if n_slots != flat_proj.shape[0]:
            raise ValueError(
                f"Slot count mismatch for pad_token_id={pad_token_id}: "
                f"found {n_slots} pad slots in input_ids, but projector produced {flat_proj.shape[0]} vectors."
            )
        out = inputs_embeds.clone()
        out[mask] = flat_proj
        return out

    def inject_bio_features(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        dna_features: torch.Tensor | None = None,
        dna_mask: torch.Tensor | None = None,
        aa_features: torch.Tensor | None = None,
        aa_mask: torch.Tensor | None = None,
        mol_features: torch.Tensor | None = None,
        mol_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project any provided frozen encoder features and scatter them onto `<|*_pad|>` slots."""
        out = inputs_embeds
        if dna_features is not None:
            proj = self.dna_proj(dna_features, dna_mask)
            out = self._scatter_modality(out, input_ids, DNA_PAD_ID, proj)
        if aa_features is not None:
            proj = self.aa_proj(aa_features, aa_mask)
            out = self._scatter_modality(out, input_ids, AA_PAD_ID, proj)
        if mol_features is not None:
            proj = self.mol_proj(mol_features, mol_mask)
            out = self._scatter_modality(out, input_ids, MOL_PAD_ID, proj)
        return out
