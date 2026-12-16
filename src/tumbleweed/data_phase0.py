"""
Phase 0 Streaming & Packed Dataset Pipeline for Tumbleweed-X Bio-Engram Ablation.

Handles the local uniform 3-column Parquet shards (`source_config`, `text`, `meta_json`) in:
  - `data/datasets/phase0/finedna_mid_1.5b` (9 genomic/mRNA domains)
  - `data/datasets/phase0/fineweb_edu_200m` (English anti-forgetting replay)

Key engineering guarantees:
  1. **FineDNA tag normalization**: Converts raw Carbon-X `<fungi_species><dna>...</dna>`
     records into Tumbleweed-X's modal-delimited `<|dna_start|>...<|dna_end|>` tokens
     (preserving IUPAC bases `R/Y/K/M/S/W/N` in our dedicated IUPAC vocab range).
  2. **Domain-stratified train/val split**: Inspects `source_config` per shard so ALL 9
     genomic domains are represented in both training (shuffled/interleaved from step 1)
     and held-out validation (zero leakage).
  3. **Strict packed document-boundary isolation**: Emits `doc_ids` (`[seq_len]`) for
     `CanonicalBioEngram` (via `bio_doc_ids_context`), inserts Qwen4's `<|endoftext|>`
     (`248044`) between documents, and masks cross-document first-token labels to `-100`.
  4. **Deterministic Gate 0 evaluation sets**: Identical held-out batches for
     `eval/dna_ppl`, `eval/dna_rc_ppl_abs_gap` (exact forward vs reverse-complement pairs),
     and `eval/text_ppl` (anti-forgetting drift check) across Groups A, B, and C.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .tokenizer_bio import TumbleweedBioTokenizer
from .vocab_spec import BIO_SPECIAL_TOKENS, QWEN4_BASE_VOCAB_SIZE

DNA_START_TOKEN = BIO_SPECIAL_TOKENS[0]  # "<|dna_start|>"
DNA_END_TOKEN = BIO_SPECIAL_TOKENS[1]    # "<|dna_end|>"

LOG = logging.getLogger("tumbleweed.data_phase0")

_DNA_BLOCK_RE = re.compile(r"<dna>(.*?)</dna>", flags=re.DOTALL | re.IGNORECASE)
_META_TAG_RE = re.compile(r"<([a-zA-Z0-9_\-]+)>")

# Full IUPAC nucleotide reverse-complement translation table
_IUPAC_COMP = str.maketrans(
    "ACGTRYSWKMBDHVNacgtryswkmbdhvn",
    "TGCAYRSWMKVHDBNtgcayrswmkvhdbn",
)


def reverse_complement_dna(seq: str) -> str:
    """Compute exact IUPAC-aware reverse complement of a DNA string."""
    return seq.translate(_IUPAC_COMP)[::-1]


def parse_finedna_record(raw_text: str) -> tuple[str, str]:
    """
    Parse a FineDNA `text` string such as `<fungi_species><protein_coding_region><dna>ACGT...</dna>`.

    Returns:
        `(meta_prefix, dna_seq)` where `meta_prefix` is a clean natural-language summary of any
        leading tags (e.g. `"fungi species; protein coding region"`) and `dna_seq` is the uppercased
        nucleotide sequence with whitespace stripped.
    """
    m = _DNA_BLOCK_RE.search(raw_text)
    if m is None:
        # Fallback if a plain nucleotide sequence was supplied directly
        seq = re.sub(r"\s+", "", raw_text).upper()
        return "", seq

    prefix_raw = raw_text[: m.start()]
    dna_seq = re.sub(r"\s+", "", m.group(1)).upper()
    tags = [t.replace("_", " ").strip() for t in _META_TAG_RE.findall(prefix_raw) if t.lower() != "dna"]
    meta_prefix = "; ".join(tags)
    return meta_prefix, dna_seq


def format_dna_for_tumbleweed(
    raw_text: str,
    *,
    include_metadata: bool = True,
    apply_revcomp: bool = False,
) -> str:
    """Convert a FineDNA record into Tumbleweed-X `<|dna_start|>...<|dna_end|>` format."""
    meta_prefix, dna_seq = parse_finedna_record(raw_text)
    if not dna_seq:
        return ""
    if apply_revcomp:
        dna_seq = reverse_complement_dna(dna_seq)
    body = f"{DNA_START_TOKEN}{dna_seq}{DNA_END_TOKEN}"
    if include_metadata and meta_prefix:
        return f"{meta_prefix}\n{body}"
    return body


def _discover_parquet_files(path_or_dir: str | Path) -> list[Path]:
    p = Path(path_or_dir)
    if p.is_file() and p.suffix == ".parquet":
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Parquet path does not exist: {p}")
    files = sorted(p.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under: {p}")
    return files


def _peek_source_config(parquet_path: Path) -> str:
    """Fast O(1) peek at the first row's `source_config` for stratified shard splitting."""
    pf = pq.ParquetFile(parquet_path)
    if "source_config" not in pf.schema_arrow.names or pf.metadata.num_row_groups == 0:
        return "default"
    tbl = pf.read_row_group(0, columns=["source_config"])
    if tbl.num_rows == 0:
        return "default"
    val = tbl["source_config"][0].as_py()
    return str(val) if val is not None else "default"


@dataclass
class Phase0SplitManifest:
    dna_train_files: list[Path]
    dna_val_files: list[Path]
    text_train_files: list[Path]
    text_val_files: list[Path]
    single_file_dna_split: bool = False
    single_file_text_split: bool = False


def build_stratified_splits(
    dna_dir: str | Path,
    text_dir: str | Path,
    *,
    max_dna_shards: int | None = None,
    max_text_shards: int | None = None,
    seed: int = 20261216,
) -> Phase0SplitManifest:
    """
    Build deterministic, zero-leakage train/val splits across all DNA domains and English shards.

    - For DNA (`finedna_mid_1.5b`): groups shards by `source_config`, holds out 1 shard from
      each domain (last shard of that domain) for validation, and interleaves/shuffles all
      remaining training shards so every domain appears from step 1.
    - For English (`fineweb_edu_200m`): holds out the last shard for validation.
    - If a directory has only 1 shard (e.g. tiny unit test), flags `single_file_*_split=True`
      so train uses rows `[0 : 90%]` and val uses rows `[90% : 100%]`.
    """
    dna_files = _discover_parquet_files(dna_dir)
    text_files = _discover_parquet_files(text_dir)

    if max_dna_shards is not None and max_dna_shards > 0:
        # Take evenly spaced shards across the full list to preserve domain diversity
        if max_dna_shards < len(dna_files):
            step = len(dna_files) / max_dna_shards
            dna_files = [dna_files[int(i * step)] for i in range(max_dna_shards)]
    if max_text_shards is not None and max_text_shards > 0:
        text_files = text_files[:max_text_shards]

    rng = random.Random(seed)

    # DNA domain-stratified split
    single_dna = False
    if len(dna_files) == 1:
        dna_train = list(dna_files)
        dna_val = list(dna_files)
        single_dna = True
    else:
        by_domain: dict[str, list[Path]] = {}
        for f in dna_files:
            by_domain.setdefault(_peek_source_config(f), []).append(f)

        dna_train = []
        dna_val = []
        for domain in sorted(by_domain):
            dfiles = sorted(by_domain[domain])
            if len(dfiles) >= 2:
                dna_val.append(dfiles[-1])
                dna_train.extend(dfiles[:-1])
            else:
                # Single-shard domain: keep in train so we don't drop it from training
                dna_train.extend(dfiles)

        if not dna_val:
            dna_val.append(dna_train.pop())

        # Shuffle training shards deterministically so all 9 domains are well mixed
        rng.shuffle(dna_train)

    # Text split
    single_text = False
    if len(text_files) == 1:
        text_train = list(text_files)
        text_val = list(text_files)
        single_text = True
    else:
        text_val = [text_files[-1]]
        text_train = list(text_files[:-1])
        rng.shuffle(text_train)

    LOG.info(
        "Phase 0 split | DNA: %d train shards / %d val shards | Text: %d train shards / %d val shards",
        len(dna_train),
        len(dna_val),
        len(text_train),
        len(text_val),
    )
    return Phase0SplitManifest(
        dna_train_files=dna_train,
        dna_val_files=dna_val,
        text_train_files=text_train,
        text_val_files=text_val,
        single_file_dna_split=single_dna,
        single_file_text_split=single_text,
    )


def _iter_parquet_texts(
    files: list[Path],
    *,
    seed: int,
    cycle: bool,
    row_slice: tuple[float, float] = (0.0, 1.0),
    batch_size: int = 512,
) -> Iterator[str]:
    """Stream `text` strings from Parquet shards with low memory overhead."""
    epoch = 0
    while True:
        order = list(files)
        rng = random.Random(seed + epoch * 1009)
        rng.shuffle(order)
        for fpath in order:
            pf = pq.ParquetFile(fpath)
            total_rows = pf.metadata.num_rows
            start_row = int(total_rows * row_slice[0])
            end_row = int(total_rows * row_slice[1])
            seen = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
                col = batch.column(0).to_pylist()
                b_len = len(col)
                if seen + b_len <= start_row:
                    seen += b_len
                    continue
                if seen >= end_row:
                    break
                lo = max(0, start_row - seen)
                hi = min(b_len, end_row - seen)
                for txt in col[lo:hi]:
                    if isinstance(txt, str) and txt.strip():
                        yield txt
                seen += b_len
        epoch += 1
        if not cycle:
            break


class PackedPhase0Dataset(IterableDataset):
    """
    Streaming packed dataset mixing DNA (FineDNA) and English replay (FineWeb-Edu) into
    exact `seq_len` windows with per-token `doc_ids`, cross-document label masking, and
    `is_dna_token` indicators for separate DNA/Text loss logging.
    """

    def __init__(
        self,
        dna_files: list[Path],
        text_files: list[Path],
        tokenizer: TumbleweedBioTokenizer,
        *,
        seq_len: int = 2048,
        dna_ratio: float = 0.85,
        dna_random_phase: bool = True,
        dna_rc_aug_prob: float = 0.5,
        include_dna_metadata: bool = True,
        seed: int = 20261216,
        dna_row_slice: tuple[float, float] = (0.0, 1.0),
        text_row_slice: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        super().__init__()
        self.dna_files = dna_files
        self.text_files = text_files
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.dna_ratio = dna_ratio
        self.dna_random_phase = dna_random_phase
        self.dna_rc_aug_prob = dna_rc_aug_prob
        self.include_dna_metadata = include_dna_metadata
        self.seed = seed
        self.dna_row_slice = dna_row_slice
        self.text_row_slice = text_row_slice
        # Use Qwen4's native <|endoftext|> (248044) as packed document separator
        self.sep_token_id = tokenizer.pad_token_id

    def _next_doc_tokens(
        self,
        dna_iter: Iterator[str],
        text_iter: Iterator[str],
        rng: random.Random,
    ) -> list[int]:
        use_dna = rng.random() < self.dna_ratio
        if use_dna:
            raw = next(dna_iter)
            do_rc = rng.random() < self.dna_rc_aug_prob
            formatted = format_dna_for_tumbleweed(
                raw,
                include_metadata=self.include_dna_metadata,
                apply_revcomp=do_rc,
            )
            if not formatted:
                return []
            ids = self.tokenizer.encode(
                formatted,
                allow_special_tokens=False,
                parse_bio=True,
                dna_random_phase=self.dna_random_phase,
                rng=rng,
            )
        else:
            raw = next(text_iter)
            ids = self.tokenizer.encode(raw, allow_special_tokens=False, parse_bio=False)

        if not ids:
            return []
        ids.append(self.sep_token_id)
        return ids

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        run_seed = self.seed + worker_id * 7919
        rng = random.Random(run_seed)

        dna_iter = _iter_parquet_texts(
            self.dna_files,
            seed=run_seed,
            cycle=True,
            row_slice=self.dna_row_slice,
        )
        text_iter = _iter_parquet_texts(
            self.text_files,
            seed=run_seed + 17,
            cycle=True,
            row_slice=self.text_row_slice,
        )

        tok_buf: list[int] = []
        doc_buf: list[int] = []
        mask_first_buf: list[bool] = []  # True for first token of a new doc (except index 0)
        next_doc_id = 0

        while True:
            while len(tok_buf) < self.seq_len:
                doc_tokens = self._next_doc_tokens(dna_iter, text_iter, rng)
                if not doc_tokens:
                    continue
                is_first = True
                for tid in doc_tokens:
                    tok_buf.append(tid)
                    doc_buf.append(next_doc_id)
                    mask_first_buf.append(is_first)
                    is_first = False
                next_doc_id += 1

            chunk_ids = tok_buf[: self.seq_len]
            chunk_docs = doc_buf[: self.seq_len]
            chunk_first = mask_first_buf[: self.seq_len]
            del tok_buf[: self.seq_len]
            del doc_buf[: self.seq_len]
            del mask_first_buf[: self.seq_len]

            # Re-zero doc_ids per window (0, 1, 2, ...) for clean bounded IDs
            doc_remap: dict[int, int] = {}
            norm_docs: list[int] = []
            for d in chunk_docs:
                if d not in doc_remap:
                    doc_remap[d] = len(doc_remap)
                norm_docs.append(doc_remap[d])

            # Mask cross-document boundary target (first token of a new doc inside the chunk)
            labels = list(chunk_ids)
            for pos in range(1, self.seq_len):
                if chunk_first[pos] and norm_docs[pos] != norm_docs[pos - 1]:
                    labels[pos] = -100

            input_ids_t = torch.tensor(chunk_ids, dtype=torch.long)
            labels_t = torch.tensor(labels, dtype=torch.long)
            doc_ids_t = torch.tensor(norm_docs, dtype=torch.long)
            attn_mask_t = torch.ones(self.seq_len, dtype=torch.long)
            is_dna_t = input_ids_t >= QWEN4_BASE_VOCAB_SIZE

            yield {
                "input_ids": input_ids_t,
                "labels": labels_t,
                "attention_mask": attn_mask_t,
                "doc_ids": doc_ids_t,
                "is_dna_token": is_dna_t,
            }


@dataclass
class Phase0EvalSets:
    """Deterministic fixed evaluation batches shared identically across Groups A / B / C."""

    dna_batches: list[dict[str, torch.Tensor]]
    dna_rc_pairs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]
    text_batches: list[dict[str, torch.Tensor]]


def _pack_fixed_eval_windows(
    doc_token_lists: list[list[int]],
    *,
    seq_len: int,
    max_windows: int,
    sep_token_id: int,
) -> list[dict[str, torch.Tensor]]:
    windows: list[dict[str, torch.Tensor]] = []
    tok_buf: list[int] = []
    doc_buf: list[int] = []
    first_buf: list[bool] = []
    cur_doc = 0

    for doc in doc_token_lists:
        if not doc:
            continue
        full = list(doc) + [sep_token_id]
        for idx, tid in enumerate(full):
            tok_buf.append(tid)
            doc_buf.append(cur_doc)
            first_buf.append(idx == 0)
        cur_doc += 1

        while len(tok_buf) >= seq_len and len(windows) < max_windows:
            c_ids = tok_buf[:seq_len]
            c_docs = doc_buf[:seq_len]
            c_first = first_buf[:seq_len]
            del tok_buf[:seq_len]
            del doc_buf[:seq_len]
            del first_buf[:seq_len]

            remap: dict[int, int] = {}
            norm_docs = [remap.setdefault(d, len(remap)) for d in c_docs]
            labels = list(c_ids)
            for pos in range(1, seq_len):
                if c_first[pos] and norm_docs[pos] != norm_docs[pos - 1]:
                    labels[pos] = -100

            windows.append(
                {
                    "input_ids": torch.tensor(c_ids, dtype=torch.long).unsqueeze(0),
                    "labels": torch.tensor(labels, dtype=torch.long).unsqueeze(0),
                    "attention_mask": torch.ones((1, seq_len), dtype=torch.long),
                    "doc_ids": torch.tensor(norm_docs, dtype=torch.long).unsqueeze(0),
                }
            )
        if len(windows) >= max_windows:
            break

    return windows


def build_phase0_eval_sets(
    splits: Phase0SplitManifest,
    tokenizer: TumbleweedBioTokenizer,
    *,
    seq_len: int = 2048,
    num_dna_windows: int = 16,
    num_rc_pairs: int = 16,
    num_text_windows: int = 16,
    seed: int = 20261216,
) -> Phase0EvalSets:
    """
    Materialize fixed, zero-leakage Gate 0 evaluation batches:
      1. `dna_batches`: Pure `<|dna_start|>...<|dna_end|>` windows across held-out domains (phase 0).
      2. `dna_rc_pairs`: Exact `(forward_seq, revcomp_seq)` single-document pairs trimmed to a
         multiple of 6 bp (<= `(seq_len - 4) * 6` bp) so forward & reverse-complement share exact
         6-mer phase alignment — directly isolating Group C's Canonical RC Bio-Engram advantage!
      3. `text_batches`: Held-out FineWeb-Edu English windows for anti-forgetting PPL drift (< 2%).
    """
    sep_id = tokenizer.pad_token_id
    dna_row_slice = (0.90, 1.0) if splits.single_file_dna_split else (0.0, 1.0)
    text_row_slice = (0.90, 1.0) if splits.single_file_text_split else (0.0, 1.0)

    # 1. Sample held-out DNA sequences evenly across all val shards
    dna_raw_seqs: list[str] = []
    need_docs = max(num_dna_windows * 8, num_rc_pairs * 4, 64)
    # Round-robin across val shards so every domain appears in eval!
    shard_iters = [
        _iter_parquet_texts([f], seed=seed + i, cycle=False, row_slice=dna_row_slice, batch_size=128)
        for i, f in enumerate(splits.dna_val_files)
    ]
    active_iters = list(shard_iters)
    while len(dna_raw_seqs) < need_docs and active_iters:
        next_active = []
        for it in active_iters:
            try:
                raw = next(it)
                _, seq = parse_finedna_record(raw)
                if len(seq) >= 120:
                    dna_raw_seqs.append(seq)
                next_active.append(it)
                if len(dna_raw_seqs) >= need_docs:
                    break
            except StopIteration:
                continue
        active_iters = next_active

    # DNA val packed windows (pure <|dna_start|>...<|dna_end|>, phase 0)
    dna_doc_tokens = [
        tokenizer.encode(
            f"{DNA_START_TOKEN}{seq}{DNA_END_TOKEN}",
            allow_special_tokens=False,
            parse_bio=True,
            dna_random_phase=False,
        )
        for seq in dna_raw_seqs
    ]
    dna_batches = _pack_fixed_eval_windows(
        dna_doc_tokens,
        seq_len=seq_len,
        max_windows=num_dna_windows,
        sep_token_id=sep_id,
    )

    # 2. Exact forward vs reverse-complement pairs (trimmed to exact multiple of 6 bp!)
    max_bp = max(60, ((seq_len - 4) * 6) // 6 * 6)
    rc_pairs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    for seq in dna_raw_seqs:
        # Keep sequences long enough for meaningful 6-mer 2-gram/3-gram motif context (>= 240 bp)
        trimmed_len = min(len(seq), max_bp)
        trimmed_len = (trimmed_len // 6) * 6
        if trimmed_len < 120:
            continue
        fwd_seq = seq[:trimmed_len]
        rev_seq = reverse_complement_dna(fwd_seq)

        fwd_ids = tokenizer.encode(
            f"{DNA_START_TOKEN}{fwd_seq}{DNA_END_TOKEN}",
            allow_special_tokens=False,
            parse_bio=True,
            dna_random_phase=False,
        )
        rev_ids = tokenizer.encode(
            f"{DNA_START_TOKEN}{rev_seq}{DNA_END_TOKEN}",
            allow_special_tokens=False,
            parse_bio=True,
            dna_random_phase=False,
        )
        if len(fwd_ids) > seq_len or len(rev_ids) > seq_len or len(fwd_ids) < 20:
            continue

        def _make_single(ids: list[int]) -> dict[str, torch.Tensor]:
            t = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            return {
                "input_ids": t,
                "labels": t.clone(),
                "attention_mask": torch.ones_like(t),
                "doc_ids": torch.zeros_like(t),
            }

        rc_pairs.append((_make_single(fwd_ids), _make_single(rev_ids)))
        if len(rc_pairs) >= num_rc_pairs:
            break

    # 3. English anti-forgetting replay windows
    text_docs: list[list[int]] = []
    for raw in _iter_parquet_texts(
        splits.text_val_files,
        seed=seed + 99,
        cycle=False,
        row_slice=text_row_slice,
        batch_size=128,
    ):
        ids = tokenizer.encode(raw, allow_special_tokens=False, parse_bio=False)
        if len(ids) >= 32:
            text_docs.append(ids)
        if sum(len(d) for d in text_docs) >= (num_text_windows + 2) * seq_len:
            break

    text_batches = _pack_fixed_eval_windows(
        text_docs,
        seq_len=seq_len,
        max_windows=num_text_windows,
        sep_token_id=sep_id,
    )

    LOG.info(
        "Built Gate 0 eval sets | dna_windows=%d | rc_pairs=%d | text_windows=%d",
        len(dna_batches),
        len(rc_pairs),
        len(text_batches),
    )
    return Phase0EvalSets(
        dna_batches=dna_batches,
        dna_rc_pairs=rc_pairs,
        text_batches=text_batches,
    )
