"""
TumbleweedBioTokenizer: Modal-delimited hybrid tokenizer built directly on top of
Qwen4's native tiktoken BPE vocabulary and Qwen4ChatEncoder protocol.

Key guarantees:
1. Tokens 0..248,319 are 100% bit-for-bit identical to Qwen4-35B-A3B.
2. Ordinary English / Chinese / code outside bio tags NEVER gets hijacked into
   DNA/AA/SMILES tokens.
3. Inside `<|dna_start|>...<|dna_end|>`: deterministic 6-mer + 1..5-mer tail +
   single-base IUPAC (`N`, etc.) encoding, with optional training-time random
   phase shift (0..5 bp) for 1-bp indel / frameshift robustness.
4. Inside `<|aa_start|>...<|aa_end|>`: exact 1-token-per-residue encoding.
5. Inside `<|mol_start|>...<|mol_end|>`: atom/bracket/bond/ring SMILES encoding
   with lossless bracket decomposition fallback (zero OOV on exotic brackets).
6. Implements Qwen4's `TokenizerProtocol` (`tokenize_segment`) so
   `apply_chat_template` preserves Qwen4's native `<think>` (248068) and blocks
   untrusted data from injecting `<|im_end|>` while still parsing bio spans.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import tiktoken
from tiktoken.load import load_tiktoken_bpe

from .vocab_spec import (
    AA_END_ID,
    AA_FEAT_END_ID,
    AA_FEAT_START_ID,
    AA_PAD_ID,
    AA_START_ID,
    BIO_SPECIAL_TOKENS,
    DNA_END_ID,
    DNA_FEAT_END_ID,
    DNA_FEAT_START_ID,
    DNA_PAD_ID,
    DNA_START_ID,
    EXTENDED_VOCAB_SIZE,
    MOL_END_ID,
    MOL_FEAT_END_ID,
    MOL_FEAT_START_ID,
    MOL_PAD_ID,
    MOL_START_ID,
    QWEN4_BASE_VOCAB_SIZE,
    BioVocabSpec,
    get_default_bio_vocab_spec,
)

# Standard Schwaller-style SMILES regex capturing bracket atoms, 2-letter halogens/metals,
# double-digit ring closures, bonds, branches, stereo, and single-char atoms.
_SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|Te|As|Na|Li|Ca|Mg|Zn|Fe|Cu|Pt|Al|Ag|Gd|Au|Ru|%\d\d|@@|.)"
)

# Inner bracket fallback splitter for rare bracket atoms (e.g. `[195Pt+2]`)
_BRACKET_INNER_REGEX = re.compile(
    r"(Br|Cl|Si|Se|Te|As|Na|Li|Ca|Mg|Zn|Fe|Cu|Pt|Al|Ag|Gd|Au|Ru|@@|[A-Za-z0-9+\-@\[\]])"
)

# Regex matching ANY of our 32 Bio Special Tokens inside text
_BIO_SPECIAL_REGEX = re.compile(
    "(" + "|".join(re.escape(tok) for tok in BIO_SPECIAL_TOKENS) + ")"
)

_QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _load_qwen4_chat_encoder_class(model_dir: Path) -> Any:
    """Dynamically load Qwen4ChatEncoder from the local checkpoint's encoding_qwen4.py."""
    enc_path = model_dir / "encoding_qwen4.py"
    if not enc_path.is_file():
        return None
    mod_name = "_tumbleweed_qwen4_encoding"
    if mod_name in sys.modules:
        return sys.modules[mod_name].Qwen4ChatEncoder
    spec = importlib.util.spec_from_file_location(mod_name, str(enc_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder


class TumbleweedBioTokenizer:
    """Hybrid Qwen4 + Omni-Bio (DNA / AA / SMILES) tokenizer with contiguous 254,080 vocab."""

    def __init__(
        self,
        qwen4_dir: str | Path,
        spec: BioVocabSpec | None = None,
    ) -> None:
        self.qwen4_dir = Path(qwen4_dir)
        self.spec = spec or get_default_bio_vocab_spec()

        vocab_file = self.qwen4_dir / "tiktoken.model"
        tok_cfg_file = self.qwen4_dir / "tokenizer_config.json"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Missing Qwen4 tiktoken.model at {vocab_file}")

        added_tokens_decoder: dict[str, Any] = {}
        if tok_cfg_file.is_file():
            cfg = json.loads(tok_cfg_file.read_text(encoding="utf-8"))
            added_tokens_decoder = cfg.get("added_tokens_decoder", {})

        known_qwen_specials: dict[int, str] = {}
        for tid_str, meta in added_tokens_decoder.items():
            content = meta["content"] if isinstance(meta, dict) else str(meta)
            known_qwen_specials[int(tid_str)] = content

        self._mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        self.num_base_bpe_tokens = len(self._mergeable_ranks)  # 248,044
        if self.num_base_bpe_tokens != 248_044:
            raise ValueError(f"Expected 248,044 Qwen4 base BPE tokens, got {self.num_base_bpe_tokens}")

        # 1. Original Qwen4 specials + reserved slots (248,044 .. 248,319)
        self.qwen_special_tokens: dict[str, int] = {
            known_qwen_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(self.num_base_bpe_tokens, QWEN4_BASE_VOCAB_SIZE)
        }
        self._qwen_id_to_special: dict[int, str] = {
            tid: tok for tok, tid in self.qwen_special_tokens.items()
        }

        # Underlying unmodified Qwen4 tiktoken encoding (0 .. 248,319)
        self._base_encoding = tiktoken.Encoding(
            name="qwen4_base",
            pat_str=_QWEN4_PAT_STR,
            mergeable_ranks=self._mergeable_ranks,
            special_tokens=self.qwen_special_tokens,
        )
        assert self._base_encoding.n_vocab == QWEN4_BASE_VOCAB_SIZE

        # Full contiguous special table including all 5,760 bio tokens for vocab export & XGrammar
        self.all_special_tokens_map: dict[str, int] = {
            **self.qwen_special_tokens,
            **self.spec.token_to_id,
        }
        self.n_words = EXTENDED_VOCAB_SIZE

        # Common token IDs expected by HF / Qwen4ChatEncoder
        self.pad_token = "<|endoftext|>"
        self.eos_token = "<|im_end|>"
        self.pad_token_id = self.qwen_special_tokens[self.pad_token]
        self.eos_token_id = self.qwen_special_tokens[self.eos_token]
        self.think_start_id = self.qwen_special_tokens["<think>"]
        self.think_end_id = self.qwen_special_tokens["</think>"]

        self._chat_encoder_cls = _load_qwen4_chat_encoder_class(self.qwen4_dir)

    @property
    def vocab_size(self) -> int:
        return self.n_words

    # ------------------------------------------------------------------
    # Modality-specific encoders (called ONLY inside bio tag boundaries)
    # ------------------------------------------------------------------
    def encode_dna_sequence(
        self,
        seq: str,
        *,
        phase_shift: int = 0,
        random_phase: bool = False,
        rng: random.Random | None = None,
    ) -> list[int]:
        """
        Encode a raw DNA string into non-overlapping 6-mers + 1..5-mer tails + single-base IUPAC.
        Whitespace inside the sequence is ignored; bases are uppercased.
        If `random_phase=True` (for training-time indel/frameshift augmentation), a random
        0..5 bp prefix is emitted as a tail token before 6-mer chunking begins.
        """
        cleaned = re.sub(r"\s+", "", seq).upper()
        if not cleaned:
            return []

        if random_phase:
            r = rng if rng is not None else random
            phase_shift = r.randint(0, 5)
        phase_shift = phase_shift % 6

        ids: list[int] = []
        dna_6mer = self.spec.dna_6mer_to_id
        dna_tail = self.spec.dna_tail_to_id
        dna_iupac = self.spec.dna_iupac_to_id
        oov_id = dna_iupac["oov"]

        # Partition sequence into contiguous canonical [ACGT]+ runs and single non-ACGT chars
        acgt_buf: list[str] = []
        first_run = True

        def flush_acgt() -> None:
            nonlocal acgt_buf, first_run
            if not acgt_buf:
                return
            run = "".join(acgt_buf)
            acgt_buf = []
            pos = 0
            if first_run and phase_shift > 0:
                first_run = False
                prefix_len = min(phase_shift, len(run))
                ids.append(dna_tail[run[:prefix_len]])
                pos = prefix_len
            else:
                first_run = False

            n = len(run)
            while pos + 6 <= n:
                ids.append(dna_6mer[run[pos : pos + 6]])
                pos += 6
            if pos < n:
                ids.append(dna_tail[run[pos:]])

        for ch in cleaned:
            if ch in ("A", "C", "G", "T"):
                acgt_buf.append(ch)
            else:
                flush_acgt()
                ids.append(dna_iupac.get(ch, oov_id))
        flush_acgt()
        return ids

    def encode_aa_sequence(self, seq: str) -> list[int]:
        """Encode a raw amino-acid sequence at exact 1-token-per-residue resolution."""
        cleaned = re.sub(r"\s+", "", seq).upper()
        aa_map = self.spec.aa_to_id
        oov_id = aa_map["oov"]
        return [aa_map.get(ch, oov_id) for ch in cleaned]

    def encode_smiles(self, smiles: str) -> list[int]:
        """
        Encode a SMILES string at atom/bracket/bond/ring resolution.
        Any rare bracket atom not in the top-160 table is losslessly decomposed inside `[...]`.
        """
        cleaned = smiles.strip()
        if not cleaned:
            return []

        mol_map = self.spec.mol_to_id
        oov_id = mol_map["oov"]
        ids: list[int] = []

        for tok in _SMILES_REGEX.findall(cleaned):
            tid = mol_map.get(tok)
            if tid is not None:
                ids.append(tid)
            elif tok.startswith("[") and tok.endswith("]"):
                # Lossless bracket decomposition (e.g., `[195Pt+2]` -> `[` `1` `9` `5` `Pt` `+` `2` `]`)
                for sub in _BRACKET_INNER_REGEX.findall(tok):
                    sub_id = mol_map.get(sub)
                    if sub_id is not None:
                        ids.append(sub_id)
                    else:
                        # Fallback to base Qwen4 BPE bytes for ultra-exotic elements like `[Os]`
                        ids.extend(self._base_encoding.encode(sub, disallowed_special=()))
            else:
                # Non-SMILES character inside `<|mol_start|>`: preserve losslessly via base BPE
                ids.extend(self._base_encoding.encode(tok, disallowed_special=()))
        return ids

    # ------------------------------------------------------------------
    # Unified modal-delimited tokenizer (implements Qwen4 TokenizerProtocol)
    # ------------------------------------------------------------------
    def _encode_plain_text(self, text: str, *, allow_special: bool) -> list[int]:
        if not text:
            return []
        if allow_special:
            return self._base_encoding.encode(text, allowed_special="all")
        return self._base_encoding.encode(text, disallowed_special=())

    def tokenize_segment(
        self,
        text: str,
        *,
        allow_special: bool = False,
        parse_bio: bool = True,
        dna_random_phase: bool = False,
        rng: random.Random | None = None,
    ) -> list[int]:
        """
        Encode a text segment while preserving Qwen4 chat control-token isolation:
        - Qwen4 chat delimiters (`<|im_start|>`, `<|im_end|>`, `<think>`, etc.) are only
          recognized when `allow_special=True`.
        - Bio modality blocks (`<|dna_start|>...<|dna_end|>`, `<|aa_start|>...<|aa_end|>`,
          `<|mol_start|>...<|mol_end|>`) and Bio special tags are parsed whenever `parse_bio=True`.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            return []
        if not parse_bio:
            return self._encode_plain_text(text, allow_special=allow_special)

        parts = _BIO_SPECIAL_REGEX.split(text)
        if len(parts) == 1:
            return self._encode_plain_text(text, allow_special=allow_special)

        ids: list[int] = []
        mode: str = "text"  # "text" | "dna" | "aa" | "mol"
        tok_to_id = self.spec.token_to_id

        for chunk in parts:
            if not chunk:
                continue
            bio_tid = tok_to_id.get(chunk)
            if bio_tid is not None:
                ids.append(bio_tid)
                if bio_tid == DNA_START_ID:
                    mode = "dna"
                elif bio_tid == DNA_END_ID and mode == "dna":
                    mode = "text"
                elif bio_tid == AA_START_ID:
                    mode = "aa"
                elif bio_tid == AA_END_ID and mode == "aa":
                    mode = "text"
                elif bio_tid == MOL_START_ID:
                    mode = "mol"
                elif bio_tid == MOL_END_ID and mode == "mol":
                    mode = "text"
                continue

            if mode == "dna":
                ids.extend(self.encode_dna_sequence(chunk, random_phase=dna_random_phase, rng=rng))
            elif mode == "aa":
                ids.extend(self.encode_aa_sequence(chunk))
            elif mode == "mol":
                ids.extend(self.encode_smiles(chunk))
            else:
                ids.extend(self._encode_plain_text(chunk, allow_special=allow_special))

        return ids

    def encode(
        self,
        text: str,
        *,
        allow_special_tokens: bool = True,
        parse_bio: bool = True,
        dna_random_phase: bool = False,
        rng: random.Random | None = None,
    ) -> list[int]:
        return self.tokenize_segment(
            text,
            allow_special=allow_special_tokens,
            parse_bio=parse_bio,
            dna_random_phase=dna_random_phase,
            rng=rng,
        )

    def decode(self, token_ids: int | list[int], *, skip_special_tokens: bool = False) -> str:
        """Losslessly decode mixed Qwen4 text + Bio token IDs back to string form."""
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        out: list[str] = []
        base_buf: list[int] = []
        bio_surface = self.spec.id_to_surface
        bio_special_ids = set(range(248_320, 248_352))
        qwen_special_ids = set(range(self.num_base_bpe_tokens, QWEN4_BASE_VOCAB_SIZE))

        def flush_base() -> None:
            if not base_buf:
                return
            out.append(self._base_encoding.decode(base_buf))
            base_buf.clear()

        for tid in ids:
            if tid < QWEN4_BASE_VOCAB_SIZE:
                if skip_special_tokens and tid in qwen_special_ids:
                    continue
                base_buf.append(tid)
            else:
                flush_base()
                if skip_special_tokens and tid in bio_special_ids:
                    continue
                out.append(bio_surface.get(tid, ""))
        flush_base()
        return "".join(out)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
    ) -> list[int]:
        """Render and tokenize OpenAI-format messages via Qwen4's native Qwen4ChatEncoder."""
        if self._chat_encoder_cls is None:
            raise RuntimeError(f"encoding_qwen4.py not found in {self.qwen4_dir}")
        encoder = self._chat_encoder_cls(self)
        segments = encoder.encode(
            list(messages),
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        return encoder.to_tokens(segments)

    def get_subword_init_ids(self, bio_token_id: int) -> list[int]:
        """
        Return original Qwen4 token IDs (in 0..248,319) representing the semantic surface
        of a newly added bio token, used for Subword-Mean Embedding & LM-Head initialization.
        """
        if bio_token_id < QWEN4_BASE_VOCAB_SIZE or bio_token_id >= EXTENDED_VOCAB_SIZE:
            raise ValueError(f"Expected bio token ID in [248320, 254079], got {bio_token_id}")

        # Semantic anchor mappings for Bio Special Tokens using Qwen4's native vision tokens
        special_anchors: dict[int, int] = {
            DNA_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            DNA_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            DNA_FEAT_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            DNA_FEAT_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            DNA_PAD_ID: self.qwen_special_tokens["<|image_pad|>"],
            AA_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            AA_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            AA_FEAT_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            AA_FEAT_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            AA_PAD_ID: self.qwen_special_tokens["<|image_pad|>"],
            MOL_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            MOL_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            MOL_FEAT_START_ID: self.qwen_special_tokens["<|vision_start|>"],
            MOL_FEAT_END_ID: self.qwen_special_tokens["<|vision_end|>"],
            MOL_PAD_ID: self.qwen_special_tokens["<|image_pad|>"],
        }
        if bio_token_id in special_anchors:
            return [special_anchors[bio_token_id]]

        surface = self.spec.id_to_surface.get(bio_token_id, "")
        if not surface:
            # Reserved / padding / oov tokens: anchor to pad_token_id
            return [self.pad_token_id]

        # Strip `<|...|>` delimiters if it's a control tag like `<|ref_start|>`
        clean_text = surface.replace("<|", "").replace("|>", "").replace("_", " ").strip()
        ids = self._base_encoding.encode(clean_text, disallowed_special=())
        return ids if ids else [self.pad_token_id]

    def verify_contiguity(self) -> bool:
        """Verify 0..254,079 forms an unbroken, collision-free token ID table (XGrammar safe)."""
        all_ids = set(self._mergeable_ranks.values()) | set(self.all_special_tokens_map.values())
        return len(all_ids) == EXTENDED_VOCAB_SIZE and min(all_ids) == 0 and max(all_ids) == EXTENDED_VOCAB_SIZE - 1
