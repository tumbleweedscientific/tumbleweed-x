"""
Content-Addressed Deduplicated Feature Bank for Tumbleweed-X Phase 1–4.

Design:
  - Scans Phase 1 & Phase 2 datasets cleanly, canonicalizes sequences/SMILES, deduplicates
    globally by `sha256(f"{modality}:{canonical_seq}")`, and splits deterministically into
    Tier-1 (`core`, labeled/reasoning/bridge sets) followed by Tier-2 (`phase2`, broad
    single-modality pretraining/instruction pools).
  - Stores embeddings in ragged-packed BF16 `.safetensors` shards (`embeddings [sum_L, D]` +
    `offsets [N+1]`) alongside compact Parquet indices (`shard_XXXXX.index.parquet`), giving
    zero padding waste, 10-50x deduplication savings (e.g. BindingDB 1.4M rows -> 2.4k AA),
    and O(1) hash lookup in Phase 2/3/4 dataloaders via `FeatureBankReader`.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import re
import zipfile
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .bio_encoders import (
    canonicalize_aa,
    canonicalize_dna,
    canonicalize_smiles,
    selfies_to_canonical_smiles,
    seq_sha256,
)

_DNA_EXTRACT_RE = re.compile(r"[ACGTNacgtn]{30,}")
_FENCED_AA_RE = re.compile(r"```\s*\n([A-Za-z\s]{20,})\n\s*```")
_FINEDNA_TAG_RE = re.compile(r"<dna>(.*?)</dna>", re.IGNORECASE | re.DOTALL)


def _canon_smiles_batch(raw_smiles_list: list[str]) -> list[tuple[str, str | None]]:
    return [(s, canonicalize_smiles(s)) for s in raw_smiles_list]


def _decode_selfies_batch(raw_selfies_list: list[str]) -> list[tuple[str, str | None]]:
    return [(s, selfies_to_canonical_smiles(s)) for s in raw_selfies_list]


def _iter_fasta_gzip(path: Path) -> Iterable[str]:
    buf: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                if buf:
                    yield "".join(buf)
                    buf = []
            else:
                buf.append(line.strip())
    if buf:
        yield "".join(buf)


def _collect_aa_entries(
    data_dir: Path,
    tier: str,
    max_aa_len: int = 32768,
) -> dict[str, tuple[str, str, set[str]]]:
    """Return `seq_hash -> (canonical_seq, highest_priority_tier, sources_set)`."""
    p1 = data_dir / "datasets" / "phase1"
    records: dict[str, tuple[str, str, set[str]]] = {}

    def _add(raw_seq: str | None, src: str, t_name: str) -> None:
        if not raw_seq:
            return
        seq = canonicalize_aa(raw_seq)
        if len(seq) < 8 or len(seq) > max_aa_len:
            return
        h = seq_sha256("aa", seq)
        if h in records:
            old_seq, old_tier, srcs = records[h]
            srcs.add(src)
            if t_name == "core" and old_tier != "core":
                records[h] = (old_seq, "core", srcs)
        else:
            records[h] = (seq, t_name, {src})

    # Tier 1: Core labeled/reasoning/bridge proteins
    if tier in ("core", "all"):
        for ds in ("bioreason_pro_sft", "bioreason_pro_rl", "bioreason_pro_test"):
            for f in sorted(glob.glob(str(p1 / ds / "**" / "*.parquet"), recursive=True)):
                tbl = pq.read_table(f, columns=["sequence"])
                for s in tbl["sequence"].to_pylist():
                    _add(s, ds, "core")

        for f in sorted(glob.glob(str(p1 / "tdc" / "dti" / "*.parquet"))):
            tbl = pq.read_table(f, columns=["Target"])
            for s in tbl["Target"].to_pylist():
                _add(s, "tdc_dti", "core")

        for fn in ("all.parquet", "pdbbind.parquet", "biolip.parquet", "moad.parquet"):
            fp = p1 / "binding_affinity" / "data" / fn
            if fp.is_file():
                tbl = pq.read_table(fp, columns=["seq"])
                src = f"binding_affinity_{fp.stem}"
                for s in tbl["seq"].to_pylist():
                    _add(s, src, "core")

    # Tier 2: Broad Swiss-Prot + Mol-Instructions protein corpus for Phase 2
    if tier in ("phase2", "all"):
        sprot = p1 / "uniprot" / "uniprot_sprot.fasta.gz"
        if sprot.is_file():
            for seq in _iter_fasta_gzip(sprot):
                _add(seq, "uniprot_sprot", "phase2")

        mol_inst_aa = p1 / "mol_instructions" / "data" / "Protein-oriented_Instructions.zip"
        if mol_inst_aa.is_file():
            with zipfile.ZipFile(mol_inst_aa) as zf:
                for member in sorted(zf.namelist()):
                    if not member.endswith(".json") or "__MACOSX" in member:
                        continue
                    rows = json.loads(zf.read(member))
                    for row in rows:
                        for field in ("input", "output"):
                            txt = row.get(field, "")
                            if not isinstance(txt, str):
                                continue
                            for m in _FENCED_AA_RE.findall(txt):
                                _add(m, "mol_instructions_aa", "phase2")

    return records


def _collect_dna_entries(
    data_dir: Path,
    tier: str,
    phase2_dna_per_domain: int = 30000,
    max_dna_len: int = 24000,
) -> dict[str, tuple[str, str, set[str]]]:
    """Return `seq_hash -> (canonical_seq, highest_priority_tier, sources_set)`."""
    p1 = data_dir / "datasets" / "phase1"
    p0 = data_dir / "datasets" / "phase0"
    records: dict[str, tuple[str, str, set[str]]] = {}

    def _add(raw_seq: str | None, src: str, t_name: str) -> None:
        if not raw_seq:
            return
        seq = canonicalize_dna(raw_seq)
        if len(seq) < 12 or len(seq) > max_dna_len:
            return
        h = seq_sha256("dna", seq)
        if h in records:
            old_seq, old_tier, srcs = records[h]
            srcs.add(src)
            if t_name == "core" and old_tier != "core":
                records[h] = (old_seq, "core", srcs)
        else:
            records[h] = (seq, t_name, {src})

    # Tier 1: Core BioReason + FineDNA SFT/RL DNA sequences
    if tier in ("core", "all"):
        for ds, cols in (
            ("wanglab_kegg", ["reference_sequence", "variant_sequence"]),
            ("wanglab_vep_coding", ["reference_sequence", "variant_sequence"]),
            ("wanglab_vep_non_snv", ["reference_sequence", "mutated_sequence"]),
        ):
            for f in sorted(glob.glob(str(p1 / ds / "**" / "*.parquet"), recursive=True)):
                tbl = pq.read_table(f, columns=cols)
                for col in cols:
                    for s in tbl[col].to_pylist():
                        _add(s, ds, "core")

        for ds, col in (("finedna_sft_mix", "messages"), ("finedna_rl_mix", "prompt")):
            for f in sorted(glob.glob(str(p1 / ds / "**" / "*.parquet"), recursive=True)):
                tbl = pq.read_table(f, columns=[col])
                for row in tbl[col].to_pylist():
                    if not row:
                        continue
                    for msg in row:
                        txt = msg.get("content", "") if isinstance(msg, dict) else str(msg)
                        for hit in _DNA_EXTRACT_RE.findall(txt):
                            _add(hit, ds, "core")

    # Tier 2: Balanced 9-domain stratified sample from FineDNA mid_1.5b for Phase 2 alignment
    if tier in ("phase2", "all") and phase2_dna_per_domain > 0:
        domain_counts: dict[str, int] = defaultdict(int)
        shards = sorted(glob.glob(str(p0 / "finedna_mid_1.5b" / "shard_*.parquet")))
        for f in shards:
            tbl = pq.read_table(f, columns=["source_config", "text"])
            cfgs = tbl["source_config"].to_pylist()
            texts = tbl["text"].to_pylist()
            for dom, txt in zip(cfgs, texts):
                dom_key = str(dom or "unknown")
                if domain_counts[dom_key] >= phase2_dna_per_domain:
                    continue
                if not isinstance(txt, str):
                    continue
                m = _FINEDNA_TAG_RE.search(txt)
                raw = m.group(1) if m else txt
                seq = canonicalize_dna(raw)
                if len(seq) < 60:
                    continue
                if len(seq) > 12000:
                    seq = seq[:12000]
                h = seq_sha256("dna", seq)
                if h not in records:
                    _add(seq, f"finedna_mid:{dom_key}", "phase2")
                    domain_counts[dom_key] += 1

    return records


def _collect_mol_entries(
    data_dir: Path,
    tier: str,
    num_workers: int | None = None,
) -> dict[str, tuple[str, str, set[str]]]:
    """Return `seq_hash -> (canonical_smiles, highest_priority_tier, sources_set)`."""
    p1 = data_dir / "datasets" / "phase1"
    workers = num_workers if num_workers is not None else min(8, max(1, os.cpu_count() or 1))
    raw_smiles_sources: dict[str, tuple[str, set[str]]] = {}
    raw_selfies_sources: dict[str, set[str]] = defaultdict(set)

    def _stage_smiles(raw: str | None, src: str, t_name: str) -> None:
        if not raw:
            return
        s = raw.strip()
        if not s:
            return
        if s in raw_smiles_sources:
            old_t, srcs = raw_smiles_sources[s]
            srcs.add(src)
            if t_name == "core" and old_t != "core":
                raw_smiles_sources[s] = ("core", srcs)
        else:
            raw_smiles_sources[s] = (t_name, {src})

    # Tier 1: TDC (11 ADMET + 3 BindingDB DTI) + Curated BindingDB/PDBbind/BioLiP/MOAD
    if tier in ("core", "all"):
        for f in sorted(glob.glob(str(p1 / "tdc" / "**" / "*.parquet"), recursive=True)):
            tbl = pq.read_table(f, columns=["Drug"])
            src = f"tdc_{Path(f).stem}"
            for s in tbl["Drug"].to_pylist():
                _stage_smiles(s, src, "core")

        for fn in ("all.parquet", "pdbbind.parquet", "biolip.parquet", "moad.parquet"):
            fp = p1 / "binding_affinity" / "data" / fn
            if not fp.is_file():
                continue
            cols = pq.ParquetFile(fp).schema_arrow.names
            col = "smiles_can" if "smiles_can" in cols else "smiles"
            tbl = pq.read_table(fp, columns=[col])
            src = f"binding_affinity_{fp.stem}"
            for s in tbl[col].to_pylist():
                _stage_smiles(s, src, "core")

    # Tier 2: Mol-Instructions Molecule-oriented (SELFIES -> SMILES)
    if tier in ("phase2", "all"):
        mol_inst = p1 / "mol_instructions" / "data" / "Molecule-oriented_Instructions.zip"
        if mol_inst.is_file():
            with zipfile.ZipFile(mol_inst) as zf:
                for member in sorted(zf.namelist()):
                    if not member.endswith(".json") or "__MACOSX" in member:
                        continue
                    rows = json.loads(zf.read(member))
                    tag = f"mol_inst_{Path(member).stem}"
                    for row in rows:
                        for field in ("input", "output"):
                            val = row.get(field, "")
                            if not isinstance(val, str):
                                continue
                            val = val.strip()
                            # SELFIES strings start with '[' and contain '][' or single bracket tokens
                            if val.startswith("[") and val.endswith("]") and " " not in val:
                                for part in val.split("."):
                                    if part.startswith("[") and part.endswith("]"):
                                        raw_selfies_sources[part].add(tag)

    records: dict[str, tuple[str, str, set[str]]] = {}

    def _merge(can: str | None, t_name: str, srcs: set[str]) -> None:
        if not can:
            return
        h = seq_sha256("mol", can)
        if h in records:
            old_can, old_t, old_srcs = records[h]
            old_srcs.update(srcs)
            if t_name == "core" and old_t != "core":
                records[h] = (old_can, "core", old_srcs)
        else:
            records[h] = (can, t_name, set(srcs))

    # Parallel RDKit canonicalization of unique raw SMILES
    if raw_smiles_sources:
        raw_keys = list(raw_smiles_sources.keys())
        chunk = 4096
        batches = [raw_keys[i : i + chunk] for i in range(0, len(raw_keys), chunk)]
        if workers > 1 and len(batches) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res_batch in ex.map(_canon_smiles_batch, batches):
                    for raw_s, can_s in res_batch:
                        t_name, srcs = raw_smiles_sources[raw_s]
                        _merge(can_s, t_name, srcs)
        else:
            for b in batches:
                for raw_s, can_s in _canon_smiles_batch(b):
                    t_name, srcs = raw_smiles_sources[raw_s]
                    _merge(can_s, t_name, srcs)

    # Parallel SELFIES -> canonical SMILES decoding
    if raw_selfies_sources:
        sf_keys = list(raw_selfies_sources.keys())
        chunk = 4096
        batches = [sf_keys[i : i + chunk] for i in range(0, len(sf_keys), chunk)]
        if workers > 1 and len(batches) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res_batch in ex.map(_decode_selfies_batch, batches):
                    for raw_sf, can_s in res_batch:
                        _merge(can_s, "phase2", raw_selfies_sources[raw_sf])
        else:
            for b in batches:
                for raw_sf, can_s in _decode_selfies_batch(b):
                    _merge(can_s, "phase2", raw_selfies_sources[raw_sf])

    return records


def build_modality_manifest(
    modality: str,
    data_dir: str | Path,
    *,
    tier: str = "all",
    phase2_dna_per_domain: int = 30000,
    num_workers: int | None = None,
    save_path: str | Path | None = None,
) -> pa.Table:
    """
    Build a deterministic, deduplicated manifest Parquet table for `modality` in `{"aa", "dna", "mol"}`.
    `core` rows always precede `phase2` rows; within each tier rows are sorted by `seq_hash`
    so shard boundaries are 100% reproducible across resume cycles and uniform in runtime.
    """
    data_path = Path(data_dir)
    if modality == "aa":
        records = _collect_aa_entries(data_path, tier=tier)
    elif modality == "dna":
        records = _collect_dna_entries(
            data_path, tier=tier, phase2_dna_per_domain=phase2_dna_per_domain
        )
    elif modality == "mol":
        records = _collect_mol_entries(data_path, tier=tier, num_workers=num_workers)
    else:
        raise ValueError(f"Unsupported modality '{modality}'; expected 'aa', 'dna', or 'mol'.")

    # Deterministic order: core first, then phase2; within each tier sorted by seq_hash
    ordered = sorted(
        records.items(),
        key=lambda kv: (0 if kv[1][1] == "core" else 1, kv[0]),
    )
    if tier == "phase2":
        ordered = [kv for kv in ordered if kv[1][1] == "phase2"]
    elif tier == "core":
        ordered = [kv for kv in ordered if kv[1][1] == "core"]

    table = pa.table(
        {
            "seq_hash": pa.array([k for k, _ in ordered], type=pa.string()),
            "sequence": pa.array([v[0] for _, v in ordered], type=pa.string()),
            "raw_len": pa.array([len(v[0]) for _, v in ordered], type=pa.int32()),
            "tier": pa.array([v[1] for _, v in ordered], type=pa.string()),
            "sources": pa.array([",".join(sorted(v[2])) for _, v in ordered], type=pa.string()),
        }
    )

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out_p, compression="zstd")

    return table


# ---------------------------------------------------------------------------
# Ragged-Packed Safetensors Shard Writer & O(1) Feature Bank Reader
# ---------------------------------------------------------------------------


def write_feature_shard(
    out_dir: str | Path,
    modality: str,
    shard_id: int,
    *,
    tier_subdir: str = "core",
    seq_hashes: Sequence[str],
    embeddings: Sequence[torch.Tensor],
    raw_lens: Sequence[int],
    tiers: Sequence[str],
    sources: Sequence[str],
    coord_modes: Sequence[int] | None = None,
) -> tuple[Path, Path]:
    """
    Write one ragged-packed BF16 shard (`features/<modality>/<tier_subdir>/shard_XXXXX.safetensors`)
    and its Parquet index (`shard_XXXXX.index.parquet`) atomically via temporary rename.
    """
    n = len(seq_hashes)
    if n == 0 or len(embeddings) != n:
        raise ValueError(f"Mismatch or empty shard: seq_hashes={n}, embeddings={len(embeddings)}")

    mod_dir = Path(out_dir) / "features" / modality / tier_subdir
    mod_dir.mkdir(parents=True, exist_ok=True)

    vec_lens = [int(t.shape[0]) for t in embeddings]
    offsets = torch.zeros(n + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(torch.tensor(vec_lens, dtype=torch.int64), dim=0)
    packed = torch.cat([t.to(dtype=torch.bfloat16).contiguous() for t in embeddings], dim=0)

    tensors: dict[str, torch.Tensor] = {
        "embeddings": packed,
        "offsets": offsets,
    }
    if coord_modes is not None:
        tensors["coord_mode"] = torch.tensor(list(coord_modes), dtype=torch.uint8)

    st_path = mod_dir / f"shard_{shard_id:05d}.safetensors"
    st_tmp = mod_dir / f".shard_{shard_id:05d}.safetensors.tmp"
    safetensors_save_file(tensors, str(st_tmp))
    st_tmp.replace(st_path)

    idx_table = pa.table(
        {
            "seq_hash": pa.array(list(seq_hashes), type=pa.string()),
            "shard_id": pa.array([shard_id] * n, type=pa.int32()),
            "row_idx": pa.array(list(range(n)), type=pa.int32()),
            "raw_len": pa.array(list(raw_lens), type=pa.int32()),
            "vec_len": pa.array(vec_lens, type=pa.int32()),
            "tier": pa.array(list(tiers), type=pa.string()),
            "sources": pa.array(list(sources), type=pa.string()),
        }
    )
    idx_path = mod_dir / f"shard_{shard_id:05d}.index.parquet"
    idx_tmp = mod_dir / f".shard_{shard_id:05d}.index.parquet.tmp"
    pq.write_table(idx_table, idx_tmp, compression="zstd")
    idx_tmp.replace(idx_path)

    return st_path, idx_path


class FeatureBankReader:
    """
    O(1) Content-Addressed Reader for Phase 2/3/4 training dataloaders.
    Scans `features/<modality>/**/shard_*.index.parquet` (across `core/` and `phase2/`)
    into memory and LRU-caches `.safetensors` shards.
    """

    def __init__(self, bank_dir: str | Path, modality: str, max_cached_shards: int = 8) -> None:
        self.mod_dir = Path(bank_dir) / "features" / modality
        self.modality = modality
        self.max_cached_shards = max_cached_shards
        self._index: dict[str, tuple[Path, int]] = {}
        self._cache: OrderedDict[Path, dict[str, torch.Tensor]] = OrderedDict()

        for idx_file in sorted(self.mod_dir.rglob("shard_*.index.parquet")):
            st_file = idx_file.with_name(idx_file.name.replace(".index.parquet", ".safetensors"))
            tbl = pq.read_table(idx_file, columns=["seq_hash", "row_idx"])
            for h, ridx in zip(
                tbl["seq_hash"].to_pylist(),
                tbl["row_idx"].to_pylist(),
            ):
                self._index[h] = (st_file, int(ridx))

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, seq_hash: str) -> bool:
        return seq_hash in self._index

    def _load_shard(self, st_path: Path) -> dict[str, torch.Tensor]:
        if st_path in self._cache:
            self._cache.move_to_end(st_path)
            return self._cache[st_path]
        data = safetensors_load_file(str(st_path))
        self._cache[st_path] = data
        if len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return data

    def get_by_hash(self, seq_hash: str) -> torch.Tensor:
        """Return `[L_out, D]` BF16 embedding tensor for `seq_hash`."""
        st_path, row_idx = self._index[seq_hash]
        shard = self._load_shard(st_path)
        offsets = shard["offsets"]
        start = int(offsets[row_idx].item())
        end = int(offsets[row_idx + 1].item())
        return shard["embeddings"][start:end]

    def get_by_sequence(self, raw_seq: str) -> torch.Tensor:
        """Canonicalize `raw_seq` for this modality and return its `[L_out, D]` embedding."""
        if self.modality == "dna":
            can = canonicalize_dna(raw_seq)
        elif self.modality == "aa":
            can = canonicalize_aa(raw_seq)
        elif self.modality == "mol":
            can = canonicalize_smiles(raw_seq)
            if can is None:
                raise KeyError(f"Invalid SMILES: {raw_seq!r}")
        else:
            raise ValueError(f"Unknown modality: {self.modality}")
        return self.get_by_hash(seq_sha256(self.modality, can))
