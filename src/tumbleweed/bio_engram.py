"""
Standalone Lightweight Canonical Bio-Engram (Layer 2 Conditional Memory for DNA / AA / SMILES).

Architecture mirrors Qwen4-35B-A3B's native `layers.1.ple` module (verified directly from
Qwen4-35B-A3B-FP8 safetensors headers):
  - 16 hash heads (8 heads x 2 n-gram orders: 2-gram & 3-gram) x 128 dim = 2,048 dim
  - Modality-salted hashing with biological canonicalization:
      * DNA 6-mers (248,352..252,447): exact O(1) GPU reverse-complement canonicalization
        so a 12-mer/18-mer motif and its reverse complement share the same memory bucket (2x sample efficiency).
      * AA single residues (253,828..253,859): dual-view hashing (half heads exact AA,
        half heads physicochemical reduced alphabet for remote homology generalization).
      * SMILES atom tokens (253,860..254,019): 2-gram & 3-gram functional-group hashing.
  - Context-aware signed-root RMSNorm gating across Qwen4's 4-stream Hyper-Connections
    (`hc_count=4`, width `8192 = 4 * 2048`) or standard single-stream (`hc_count=1`).
  - Causal depthwise dilated Conv1d (`kernel_size=4`, configurable dilation) with strict
    document-boundary (`doc_ids`) reset so packed sequences never cross-contaminate.
  - Zero-initialized residual gate (`alpha = 0`) so step-0 output is mathematically identical
    to unmodified Qwen4-35B-A3B.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab_spec import (
    AA_COUNT,
    AA_OFFSET,
    DNA_6MER_COUNT,
    DNA_6MER_OFFSET,
    DNA_IUPAC_COUNT,
    DNA_IUPAC_OFFSET,
    DNA_TAIL_COUNT,
    DNA_TAIL_OFFSET,
    EXTENDED_VOCAB_SIZE,
    MODALITY_AA,
    MODALITY_DNA,
    MODALITY_MOL,
    MODALITY_TEXT,
    MOL_COUNT,
    MOL_OFFSET,
    QWEN4_BASE_VOCAB_SIZE,
    BioVocabSpec,
    get_default_bio_vocab_spec,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    cand = max(3, n | 1)
    while not _is_prime(cand):
        cand += 2
    return cand


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


@dataclass
class BioEngramConfig:
    hidden_size: int = 2048
    hc_count: int = 4  # Qwen4-35B-A3B uses 4-stream Hyper-Connections (4 * 2048 = 8192)
    heads_per_ngram: int = 8  # 8 heads for 2-gram + 8 heads for 3-gram = 16 heads total
    head_dim: int = 128  # 16 * 128 = 2048 == hidden_size
    buckets_per_head: int = 125_003  # 16 * 125k * 128 ~= 256M params (~512 MB BF16)
    conv_kernel_size: int = 4
    conv_dilation: int = 3
    use_dna_canonical_rc: bool = True  # Set False in Phase 0 Group B ablation!
    use_aa_reduced_alphabet: bool = True
    rms_norm_eps: float = 1e-6

    @property
    def num_heads(self) -> int:
        return self.heads_per_ngram * 2  # n=2 and n=3

    @property
    def ple_embed_dim(self) -> int:
        return self.num_heads * self.head_dim


class CanonicalBioEngram(nn.Module):
    """Standalone Layer-2 conditional memory module strictly scoped to biological tokens."""

    def __init__(
        self,
        config: BioEngramConfig | None = None,
        vocab_spec: BioVocabSpec | None = None,
    ) -> None:
        super().__init__()
        self.config = config or BioEngramConfig()
        self.spec = vocab_spec or get_default_bio_vocab_spec()

        cfg = self.config
        num_heads = cfg.num_heads  # 16
        ple_dim = cfg.ple_embed_dim  # 2048
        hc_dim = cfg.hc_count * cfg.hidden_size  # 8192 for Qwen4

        # Distinct prime bucket sizes per head to minimize cross-head hash collisions
        head_primes: list[int] = []
        p = cfg.buckets_per_head
        for _ in range(num_heads):
            p = _next_prime(p)
            head_primes.append(p)
            p += 2

        offsets = [0]
        for sz in head_primes[:-1]:
            offsets.append(offsets[-1] + sz)
        self.total_buckets = sum(head_primes)

        self.register_buffer("head_vocab_sizes", torch.tensor(head_primes, dtype=torch.long), persistent=True)
        self.register_buffer("head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)

        # Deterministic odd large multipliers per head for (t, t-1, t-2) multiplicative-XOR hashing
        # Seeded reproducibly so checkpoints and multi-rank init always match
        gen = torch.Generator().manual_seed(20261216)
        mults = torch.randint(low=1_000_003, high=2_000_000_000, size=(num_heads, 3), generator=gen, dtype=torch.long)
        mults = (mults * 2) + 1  # enforce odd coprime multipliers
        self.register_buffer("hash_multipliers", mults, persistent=True)

        # Modality salt constants (for DNA, AA, Mol isolation inside the shared Bio-Engram table)
        self.register_buffer(
            "modality_salts",
            torch.tensor([0, 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D], dtype=torch.long),
            persistent=True,
        )

        # O(1) GPU lookup tables for biological canonicalization:
        # 1) DNA 6-mer reverse complement map (4096 entries -> revcomp token_id)
        self.register_buffer(
            "dna_6mer_rc_lut",
            torch.tensor(self.spec.dna_6mer_rc_ids, dtype=torch.long),
            persistent=False,
        )
        # 2) AA physicochemical reduced class map (32 entries -> 0..6)
        self.register_buffer(
            "aa_reduced_lut",
            torch.tensor(self.spec.aa_reduced_classes, dtype=torch.long),
            persistent=False,
        )

        # Main compact sparse lookup table (~256M params at default config)
        self.table = nn.Embedding(self.total_buckets, cfg.head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        # Qwen4-matched gating & dilated depthwise conv layers
        self.key_proj = nn.Linear(ple_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(ple_dim, cfg.hidden_size, bias=False)
        self.norm_query = RMSNorm(hc_dim, eps=cfg.rms_norm_eps)
        self.norm_key = RMSNorm(hc_dim, eps=cfg.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, eps=cfg.rms_norm_eps)

        # Causal depthwise 1D dilated convolution over the hc_count * hidden_size stream
        self.conv1d = nn.Conv1d(
            in_channels=hc_dim,
            out_channels=hc_dim,
            kernel_size=cfg.conv_kernel_size,
            dilation=cfg.conv_dilation,
            groups=hc_dim,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)

        # Zero-initialized per-branch residual gate -> EXACT 0.0 contribution at step 0!
        self.res_gate = nn.Parameter(torch.zeros(cfg.hc_count))

    @staticmethod
    def _classify_modality(input_ids: torch.Tensor) -> torch.Tensor:
        """Map every token ID to MODALITY_{TEXT=0, DNA=1, AA=2, MOL=3}."""
        mod = torch.zeros_like(input_ids, dtype=torch.long)
        dna_end = DNA_IUPAC_OFFSET + DNA_IUPAC_COUNT
        is_dna = (input_ids >= DNA_6MER_OFFSET) & (input_ids < dna_end)
        is_aa = (input_ids >= AA_OFFSET) & (input_ids < AA_OFFSET + AA_COUNT)
        is_mol = (input_ids >= MOL_OFFSET) & (input_ids < MOL_OFFSET + MOL_COUNT)
        mod = torch.where(is_dna, torch.tensor(MODALITY_DNA, device=input_ids.device, dtype=torch.long), mod)
        mod = torch.where(is_aa, torch.tensor(MODALITY_AA, device=input_ids.device, dtype=torch.long), mod)
        mod = torch.where(is_mol, torch.tensor(MODALITY_MOL, device=input_ids.device, dtype=torch.long), mod)
        return mod

    def _revcomp_token_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Vectorized O(1) GPU reverse-complement ID lookup for DNA 6-mer tokens."""
        is_6mer = (ids >= DNA_6MER_OFFSET) & (ids < DNA_6MER_OFFSET + DNA_6MER_COUNT)
        safe_idx = torch.where(is_6mer, ids - DNA_6MER_OFFSET, torch.zeros_like(ids))
        rc = self.dna_6mer_rc_lut[safe_idx]
        return torch.where(is_6mer, rc, ids)

    def _canonicalize_ngram(
        self,
        t0: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor | None,
        modality: torch.Tensor,
        use_reduced_aa: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Apply biological canonicalization to suffix n-grams:
        - DNA 6-mer 2-gram (t1, t0) -> min((t1, t0), (rc(t0), rc(t1))) lexicographically.
        - DNA 6-mer 3-gram (t2, t1, t0) -> min((t2, t1, t0), (rc(t0), rc(t1), rc(t2))).
        - AA reduced-alphabet view -> map AA token IDs to physicochemical class IDs 0..6.
        """
        c0, c1, c2 = t0, t1, t2

        if self.config.use_dna_canonical_rc:
            lo = DNA_6MER_OFFSET
            hi = DNA_6MER_OFFSET + DNA_6MER_COUNT
            is_6mer0 = (t0 >= lo) & (t0 < hi)
            is_6mer1 = (t1 >= lo) & (t1 < hi)
            rc0 = self._revcomp_token_ids(t0)
            rc1 = self._revcomp_token_ids(t1)
            if t2 is None:
                valid_dna = (modality == MODALITY_DNA) & is_6mer0 & is_6mer1
                pick_rc = valid_dna & ((rc0 < t1) | ((rc0 == t1) & (rc1 < t0)))
                c1 = torch.where(pick_rc, rc0, t1)
                c0 = torch.where(pick_rc, rc1, t0)
            else:
                is_6mer2 = (t2 >= lo) & (t2 < hi)
                valid_dna = (modality == MODALITY_DNA) & is_6mer0 & is_6mer1 & is_6mer2
                rc2 = self._revcomp_token_ids(t2)
                pick_rc = valid_dna & (
                    (rc0 < t2)
                    | ((rc0 == t2) & (rc1 < t1))
                    | ((rc0 == t2) & (rc1 == t1) & (rc2 < t0))
                )
                c2 = torch.where(pick_rc, rc0, t2)
                c1 = torch.where(pick_rc, rc1, t1)
                c0 = torch.where(pick_rc, rc2, t0)

        if use_reduced_aa and self.config.use_aa_reduced_alphabet:
            is_aa = modality == MODALITY_AA
            for name, arr in (("0", c0), ("1", c1), ("2", c2)):
                if arr is None:
                    continue
                valid_aa = is_aa & (arr >= AA_OFFSET) & (arr < AA_OFFSET + AA_COUNT)
                safe_idx = torch.where(valid_aa, arr - AA_OFFSET, torch.zeros_like(arr))
                mapped = self.aa_reduced_lut[safe_idx] + AA_OFFSET
                if name == "0":
                    c0 = torch.where(valid_aa, mapped, c0)
                elif name == "1":
                    c1 = torch.where(valid_aa, mapped, c1)
                else:
                    c2 = torch.where(valid_aa, mapped, c2)

        return c0, c1, c2

    def compute_hash_indices(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute multi-head hash table indices `[B, T, num_heads]` and active bio mask `[B, T]`.
        Respects both modality boundaries and packed `doc_ids` boundaries.
        """
        B, T = input_ids.shape
        device = input_ids.device

        modality = self._classify_modality(input_ids)
        bio_active = modality != MODALITY_TEXT

        # Shift token IDs by 1 and 2 positions with strict modality & document boundary masking
        t0 = input_ids
        t1 = F.pad(input_ids[:, :-1], (1, 0), value=0)
        t2 = F.pad(input_ids[:, :-2], (2, 0), value=0)

        mod1 = F.pad(modality[:, :-1], (1, 0), value=MODALITY_TEXT)
        mod2 = F.pad(modality[:, :-2], (2, 0), value=MODALITY_TEXT)

        same_m1 = mod1 == modality
        same_m2 = (mod2 == modality) & same_m1

        if doc_ids is not None:
            d1 = F.pad(doc_ids[:, :-1], (1, 0), value=-1)
            d2 = F.pad(doc_ids[:, :-2], (2, 0), value=-1)
            same_m1 = same_m1 & (d1 == doc_ids)
            same_m2 = same_m2 & (d2 == doc_ids)

        t1 = torch.where(same_m1, t1, torch.zeros_like(t1))
        t2 = torch.where(same_m2, t2, torch.zeros_like(t2))

        # Precompute exact & reduced-AA canonicalized 2-gram and 3-gram views
        g2_exact = self._canonicalize_ngram(t0, t1, None, modality, use_reduced_aa=False)
        g2_red = self._canonicalize_ngram(t0, t1, None, modality, use_reduced_aa=True)
        g3_exact = self._canonicalize_ngram(t0, t1, t2, modality, use_reduced_aa=False)
        g3_red = self._canonicalize_ngram(t0, t1, t2, modality, use_reduced_aa=True)

        salts = self.modality_salts[modality]  # [B, T]
        h_per = self.config.heads_per_ngram
        half_h = h_per // 2
        indices_list: list[torch.Tensor] = []

        # First h_per heads: 2-gram (first half exact AA, second half reduced AA)
        for h in range(h_per):
            c0, c1, _ = g2_exact if h < half_h else g2_red
            m0, m1, _ = self.hash_multipliers[h]
            raw = (c0 * m0) ^ (c1 * m1) ^ salts
            bucket = torch.remainder(raw.abs(), self.head_vocab_sizes[h]) + self.head_offsets[h]
            indices_list.append(bucket)

        # Next h_per heads: 3-gram (first half exact AA, second half reduced AA)
        for h in range(h_per, 2 * h_per):
            c0, c1, c2 = g3_exact if (h - h_per) < half_h else g3_red
            assert c2 is not None
            m0, m1, m2 = self.hash_multipliers[h]
            raw = (c0 * m0) ^ (c1 * m1) ^ (c2 * m2) ^ salts
            bucket = torch.remainder(raw.abs(), self.head_vocab_sizes[h]) + self.head_offsets[h]
            indices_list.append(bucket)

        indices = torch.stack(indices_list, dim=-1)  # [B, T, 16]
        return indices, bio_active

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: `[B, T, hc_count, hidden_size]` (Qwen4 4-stream HC)
                           or `[B, T, hc_count * hidden_size]` (flattened)
                           or `[B, T, hidden_size]` when `hc_count == 1`.
            input_ids:     `[B, T]` integer token IDs.
            doc_ids:       Optional `[B, T]` document IDs for sequence packing isolation.

        Returns:
            Delta tensor matching `hidden_states.shape` (strictly 0 on text tokens and 0 at step 0).
        """
        orig_shape = hidden_states.shape
        B, T = input_ids.shape
        hc = self.config.hc_count
        D = self.config.hidden_size

        if hidden_states.ndim == 4:
            # [B, T, hc, D] -> [B, T, hc * D]
            h_flat = hidden_states.reshape(B, T, hc * D)
        elif hidden_states.ndim == 3 and hidden_states.shape[-1] == hc * D:
            h_flat = hidden_states
        else:
            raise ValueError(
                f"Expected hidden_states shape [B, T, {hc}, {D}] or [B, T, {hc * D}], got {tuple(orig_shape)}"
            )

        indices, bio_active = self.compute_hash_indices(input_ids, doc_ids=doc_ids)

        # Fast-path zero return when batch contains zero bio sequence tokens (pure text batch)
        if not bool(bio_active.any()):
            return torch.zeros_like(hidden_states)

        # 1. O(1) sparse embedding lookup: [B, T, 16, 128] -> [B, T, 2048]
        emb = self.table(indices).reshape(B, T, self.config.ple_embed_dim)
        bio_mask_f = bio_active.unsqueeze(-1).to(emb.dtype)  # [B, T, 1]
        emb = emb * bio_mask_f

        # 2. Context-aware signed-root gating across all hc_count branches (Qwen4 PLE style)
        q = self.norm_query(h_flat).view(B, T, hc, D)
        k = self.norm_key(self.key_proj(emb)).view(B, T, hc, D)
        v = self.value_proj(emb)  # [B, T, D]

        dot = (q * k).sum(dim=-1) / math.sqrt(D)  # [B, T, hc]
        signed_root = torch.sign(dot) * torch.sqrt(dot.abs() + 1e-6)
        gate = torch.sigmoid(signed_root).unsqueeze(-1)  # [B, T, hc, 1]

        gated = (gate * v.unsqueeze(2)).reshape(B, T, hc * D)  # [B, T, hc*D]
        gated = gated * bio_mask_f

        # 3. Causal depthwise dilated Conv1d with optional document-boundary masking
        k_size = self.config.conv_kernel_size
        dil = self.config.conv_dilation
        pad_left = (k_size - 1) * dil
        if doc_ids is None:
            conv_in = F.pad(gated.transpose(1, 2), (pad_left, 0))
            conv_out = self.conv1d(conv_in).transpose(1, 2)
        else:
            # Explicit dilated causal sum masked by doc_ids so packed documents NEVER leak!
            w = self.conv1d.weight.squeeze(1)  # [hc*D, k_size]
            conv_out = torch.zeros_like(gated)
            for tap in range(k_size):
                lag = (k_size - 1 - tap) * dil
                if lag == 0:
                    shifted = gated
                    valid = torch.ones((B, T, 1), device=gated.device, dtype=gated.dtype)
                elif lag < T:
                    shifted = F.pad(gated[:, :-lag, :], (0, 0, lag, 0))
                    d_lag = F.pad(doc_ids[:, :-lag], (lag, 0), value=-1)
                    valid = (d_lag == doc_ids).unsqueeze(-1).to(gated.dtype)
                else:
                    continue
                conv_out = conv_out + (shifted * valid) * w[:, tap].view(1, 1, -1)

        out = gated + F.silu(self.norm_conv(conv_out))
        out = out.view(B, T, hc, D) * self.res_gate.view(1, 1, hc, 1)
        out = out * bio_mask_f.unsqueeze(-1)

        return out.reshape(orig_shape).to(hidden_states.dtype)
