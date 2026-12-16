#!/usr/bin/env python3
"""
Tumbleweed-X Phase 0 & Phase 1 Resumable Asset Downloader.

Features:
- Strict streaming truncation for giant pretraining corpora (FineDNA mid_*, FineWeb-Edu)
- Resumable Hugging Face snapshot_download (with hf_transfer / xet when available)
- Resumable HTTP Range downloads for UniProt, ClinVar, PharmGKB/ClinPGx
- Isolated PyTDC subprocess download to avoid dependency conflicts
- Per-task `.done` markers & fault isolation so re-running retries only failed items
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote, urlparse


def _sanitize_runtime_env() -> list[str]:
    """
    Remove stale CA bundle paths (e.g. deleted /tmp/proxy_cert_*.pem inherited by a
    long-lived tmux server) and unreachable loopback proxies before importing HTTP libs.
    """
    notes: list[str] = []
    ca_vars = (
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "AWS_CA_BUNDLE",
        "PIP_CERT",
        "GIT_SSL_CAINFO",
        "NODE_EXTRA_CA_CERTS",
        "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
    )
    for var in ca_vars:
        val = os.environ.get(var)
        if val and not Path(val).exists():
            os.environ.pop(var, None)
            notes.append(f"Unset stale {var}={val} (path does not exist)")

    proxy_vars = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
    for var in proxy_vars:
        val = os.environ.get(var)
        if not val:
            continue
        parsed = urlparse(val if "://" in val else f"http://{val}")
        host = parsed.hostname
        port = parsed.port
        if host in ("127.0.0.1", "localhost") and port:
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    pass
            except OSError:
                os.environ.pop(var, None)
                notes.append(f"Unset unreachable loopback {var}={val}")
    return notes


_ENV_SANITIZE_NOTES = _sanitize_runtime_env()

# Enable fast HF transfer only if package is installed (respecting user overrides)
if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from tqdm import tqdm


LOG = logging.getLogger("tumbleweed.download")


@dataclass
class TaskSpec:
    task_id: str
    phase: str  # "phase0" | "phase1"
    description: str
    fn: Callable[[Path], None]


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)


def done_marker(data_dir: Path, task_id: str) -> Path:
    d = data_dir / ".state"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{task_id}.done"


def mark_done(data_dir: Path, task_id: str, meta: dict | None = None) -> None:
    payload = {"task_id": task_id, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if meta:
        payload.update(meta)
    done_marker(data_dir, task_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def download_hf_model(
    repo_id: str,
    local_dir: Path,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    max_workers: int = 8,
    retries: int = 20,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Downloading HF model %s -> %s (workers=%d)", repo_id, local_dir, max_workers)
    last_err: Exception | None = None
    consec_zero_progress = 0
    attempt = 0
    while consec_zero_progress < retries:
        attempt += 1
        before = _dir_bytes(local_dir)
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                max_workers=max_workers,
            )
            return
        except Exception as exc:
            last_err = exc
            after = _dir_bytes(local_dir)
            delta_mb = (after - before) / (1024 * 1024)
            if delta_mb >= 1.0:
                consec_zero_progress = 0
                wait = 5
                LOG.warning(
                    "HF snapshot_download transient error on %s after +%.1f MB progress (resetting retry counter): %s",
                    repo_id,
                    delta_mb,
                    exc,
                )
            else:
                consec_zero_progress += 1
                wait = min(60, 5 * consec_zero_progress)
                LOG.warning(
                    "HF snapshot_download retry %d/%d (attempt #%d) for %s: %s (sleep %ds)",
                    consec_zero_progress,
                    retries,
                    attempt,
                    repo_id,
                    exc,
                    wait,
                )
            time.sleep(wait)
    raise RuntimeError(f"HF snapshot_download failed after {retries} consecutive zero-progress retries for {repo_id}: {last_err}")


def download_modelscope_model(
    repo_id: str,
    local_dir: Path,
    revision: str = "master",
    max_workers: int = 6,
) -> None:
    """
    Download a ModelScope model repo directly via its REST manifest + Alibaba Cloud OSS CDN
    with HTTP Range resume, exact-size verification, and multi-worker concurrency.
    Zero extra SDK dependencies (no conflict with datasets>=5 / huggingface-hub>=2).
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files"
    LOG.info("Fetching ModelScope file manifest: %s (revision=%s)", repo_id, revision)

    resp = None
    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            resp = requests.get(api_url, params={"Recursive": "True", "Revision": revision}, timeout=(20, 40))
            resp.raise_for_status()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(min(20, 2**attempt))
    if resp is None:
        raise RuntimeError(f"Failed to fetch ModelScope manifest for {repo_id}: {last_err}")

    files = [f for f in resp.json().get("Data", {}).get("Files", []) if f.get("Type") == "blob"]
    if not files:
        raise RuntimeError(f"ModelScope manifest returned 0 files for {repo_id}")

    total_bytes = sum(int(f.get("Size", 0)) for f in files)
    LOG.info("ModelScope %s: %d files, %.2f GB total -> %s", repo_id, len(files), total_bytes / (1024**3), local_dir)

    pending: list[tuple[str, int]] = []
    already_bytes = 0
    for f in files:
        rel = f["Path"]
        expected = int(f.get("Size", 0))
        dest = local_dir / rel
        if dest.exists() and (expected == 0 or dest.stat().st_size == expected):
            already_bytes += expected
        else:
            pending.append((rel, expected))

    LOG.info(
        "ModelScope %s: %d/%d files already complete (%.2f GB), %d remaining",
        repo_id,
        len(files) - len(pending),
        len(files),
        already_bytes / (1024**3),
        len(pending),
    )
    if not pending:
        return

    # Sort smallest config files first, then safetensors shards in order
    pending.sort(key=lambda x: (x[1] > 10 * 1024 * 1024, x[0]))

    def _download_one(item: tuple[str, int]) -> None:
        rel, expected = item
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        url = f"https://modelscope.cn/models/{repo_id}/resolve/{revision}/{quote(rel, safe='/')}"

        last_file_err: Exception | None = None
        for attempt in range(1, 7):
            try:
                existing = part.stat().st_size if part.exists() else 0
                if expected > 0 and existing > expected:
                    part.unlink(missing_ok=True)
                    existing = 0
                headers = {"User-Agent": "tumbleweed-x-downloader/1.0"}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"

                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                    if r.status_code == 416 and expected > 0 and existing == expected:
                        part.replace(dest)
                        return
                    r.raise_for_status()
                    if r.status_code == 200 and existing > 0:
                        existing = 0
                        mode = "wb"
                    else:
                        mode = "ab" if existing > 0 else "wb"

                    with open(part, mode) as fp:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fp.write(chunk)

                final_sz = part.stat().st_size
                if expected > 0 and final_sz != expected:
                    raise IOError(f"Size mismatch for {rel}: got {final_sz}, expected {expected}")
                part.replace(dest)
                LOG.info("  [ModelScope OK] %s (%.2f MB)", rel, final_sz / (1024 * 1024))
                return
            except Exception as exc:
                last_file_err = exc
                wait = min(30, 2**attempt)
                LOG.warning("  [ModelScope retry %d/6] %s: %s (sleep %ds)", attempt, rel, exc, wait)
                time.sleep(wait)

        raise RuntimeError(f"ModelScope failed for {rel}: {last_file_err}")

    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {pool.submit(_download_one, item): item[0] for item in pending}
        for fut in concurrent.futures.as_completed(fut_map):
            rel = fut_map[fut]
            try:
                fut.result()
            except Exception as exc:
                LOG.error("ModelScope file failed: %s -> %s", rel, exc)
                failures.append(f"{rel}: {exc}")

    if failures:
        raise RuntimeError(f"ModelScope incomplete ({len(failures)} failed): {failures[:3]}")


def download_hf_dataset_full(
    repo_id: str,
    local_dir: Path,
    config_name: str | None = None,
    splits: list[str] | None = None,
    retries: int = 6,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Downloading HF dataset %s (config=%s) -> %s", repo_id, config_name, local_dir)
    ds_obj = None
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if config_name is not None:
                ds_obj = load_dataset(repo_id, config_name)
            else:
                ds_obj = load_dataset(repo_id)
            break
        except Exception as exc:
            if config_name is None and "Dataset scripts are no longer supported" in str(exc):
                LOG.warning("Dataset %s uses legacy script; falling back to snapshot_download.", repo_id)
                snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir), max_workers=6)
                return
            last_err = exc
            wait = min(45, 3 * attempt)
            LOG.warning("HF load_dataset retry %d/%d for %s: %s (sleep %ds)", attempt, retries, repo_id, exc, wait)
            time.sleep(wait)
    if ds_obj is None:
        raise RuntimeError(f"HF load_dataset failed after {retries} retries for {repo_id}: {last_err}")

    if hasattr(ds_obj, "keys"):
        target_splits = splits if splits else list(ds_obj.keys())
        for split in target_splits:
            if split not in ds_obj:
                continue
            out_path = local_dir / f"{split}.parquet"
            LOG.info("  Writing split=%s (%d rows) -> %s", split, len(ds_obj[split]), out_path)
            ds_obj[split].to_parquet(str(out_path))
    else:
        out_path = local_dir / "train.parquet"
        LOG.info("  Writing single split (%d rows) -> %s", len(ds_obj), out_path)
        ds_obj.to_parquet(str(out_path))


def _extract_text_for_length(row: dict) -> str:
    for key in ("text", "sequence", "dna", "seq", "content", "input"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    # Fallback: concatenate any string fields
    parts = [v for v in row.values() if isinstance(v, str)]
    return "".join(parts)


def stream_hf_to_parquet_shards(
    repo_id: str,
    configs: list[str | None],
    out_dir: Path,
    target_tokens: int,
    chars_per_token: float,
    rows_per_shard: int = 20_000,
    split: str = "train",
) -> None:
    """
    Stream rows from one or more HF dataset configs and write Parquet shards
    until `target_tokens` (estimated via chars / chars_per_token) is reached.
    Supports resuming from existing shards & progress.json.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.json"

    tokens_so_far = 0
    rows_so_far = 0
    shard_idx = 0
    if progress_file.exists():
        state = json.loads(progress_file.read_text(encoding="utf-8"))
        tokens_so_far = int(state.get("tokens_so_far", 0))
        rows_so_far = int(state.get("rows_so_far", 0))
        shard_idx = int(state.get("shard_idx", 0))
        LOG.info(
            "Resuming %s from shard=%d, rows=%d, tokens=%d / %d",
            repo_id,
            shard_idx,
            rows_so_far,
            tokens_so_far,
            target_tokens,
        )

    if tokens_so_far >= target_tokens:
        LOG.info("Target already reached for %s (%d >= %d)", repo_id, tokens_so_far, target_tokens)
        return

    # Open iterators for all configs and round-robin across them
    streams = []
    for cfg in configs:
        LOG.info("Opening streaming iterator: %s config=%s split=%s", repo_id, cfg, split)
        ds = (
            load_dataset(repo_id, cfg, split=split, streaming=True)
            if cfg is not None
            else load_dataset(repo_id, split=split, streaming=True)
        )
        streams.append((cfg or "default", iter(ds)))

    # Fast-forward skipped rows if resuming
    skipped = 0
    if rows_so_far > 0:
        LOG.info("Skipping %d already-saved rows across %d stream(s)...", rows_so_far, len(streams))
        idx = 0
        while skipped < rows_so_far and streams:
            cfg_name, it = streams[idx % len(streams)]
            try:
                next(it)
                skipped += 1
                idx += 1
            except StopIteration:
                streams.pop(idx % len(streams))

    buf: list[dict] = []
    pbar = tqdm(
        total=target_tokens,
        initial=tokens_so_far,
        unit="tok",
        unit_scale=True,
        desc=out_dir.name,
    )

    def flush_shard() -> None:
        nonlocal shard_idx, buf
        if not buf:
            return
        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        tmp_path = out_dir / f"shard_{shard_idx:05d}.parquet.tmp"
        table = pa.Table.from_pylist(buf)
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(shard_path)
        shard_idx += 1
        buf = []
        progress_file.write_text(
            json.dumps(
                {
                    "repo_id": repo_id,
                    "configs": configs,
                    "tokens_so_far": tokens_so_far,
                    "rows_so_far": rows_so_far,
                    "shard_idx": shard_idx,
                    "target_tokens": target_tokens,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    rr_idx = 0
    while tokens_so_far < target_tokens and streams:
        pos = rr_idx % len(streams)
        cfg_name, it = streams[pos]
        try:
            row = next(it)
        except StopIteration:
            LOG.info("Stream exhausted: %s/%s", repo_id, cfg_name)
            streams.pop(pos)
            continue

        rr_idx += 1
        text = _extract_text_for_length(row)
        if not text:
            continue
        est_toks = max(1, int(len(text) / chars_per_token))
        # Use a uniform 3-column Arrow schema so heterogeneous configs never collide on column types
        meta = {k: v for k, v in row.items() if v is not text}
        clean_row = {
            "source_config": str(cfg_name),
            "text": text,
            "meta_json": json.dumps(meta, ensure_ascii=False, default=str),
        }
        buf.append(clean_row)
        rows_so_far += 1
        tokens_so_far += est_toks
        pbar.update(est_toks)

        if len(buf) >= rows_per_shard:
            flush_shard()

    flush_shard()
    pbar.close()
    LOG.info(
        "Completed streaming %s -> %s: %d shards, %d rows, ~%d tokens",
        repo_id,
        out_dir,
        shard_idx,
        rows_so_far,
        tokens_so_far,
    )


def download_http_resumable(urls: list[str], dest_path: Path, retries: int = 4) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    last_err: Exception | None = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                existing = part_path.stat().st_size if part_path.exists() else 0
                headers = {"User-Agent": "tumbleweed-x-downloader/1.0"}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"

                LOG.info("Downloading %s (attempt %d/%d, resume=%d B)", url, attempt, retries, existing)
                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as resp:
                    if resp.status_code == 416:
                        # Already complete
                        part_path.replace(dest_path)
                        return
                    resp.raise_for_status()

                    if resp.status_code == 200 and existing > 0:
                        # Server ignored Range header; restart clean
                        existing = 0
                        mode = "wb"
                    else:
                        mode = "ab" if existing > 0 else "wb"

                    total = int(resp.headers.get("Content-Length", 0))
                    total_all = existing + total if total > 0 else None

                    with (
                        open(part_path, mode) as f,
                        tqdm(
                            total=total_all,
                            initial=existing,
                            unit="B",
                            unit_scale=True,
                            desc=dest_path.name,
                        ) as bar,
                    ):
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                bar.update(len(chunk))

                part_path.replace(dest_path)
                LOG.info("Saved %s (%d bytes)", dest_path, dest_path.stat().st_size)
                return
            except Exception as exc:
                last_err = exc
                wait = min(30, 2**attempt)
                LOG.warning("Failed %s (attempt %d): %s — retrying in %ds", url, attempt, exc, wait)
                time.sleep(wait)

    raise RuntimeError(f"All URLs failed for {dest_path.name}: {last_err}")


# =============================================================================
# Individual Task Functions
# =============================================================================


def task_fineweb_edu_200m(data_dir: Path) -> None:
    stream_hf_to_parquet_shards(
        repo_id="HuggingFaceFW/fineweb-edu",
        configs=["sample-10BT"],
        out_dir=data_dir / "datasets" / "phase0" / "fineweb_edu_200m",
        target_tokens=200_000_000,
        chars_per_token=4.0,
        rows_per_shard=20_000,
    )


def task_finedna_mid_1_5b(data_dir: Path) -> None:
    """
    Download raw Parquet shards across FineDNA's 9 DNA/mRNA mid-training folders using
    native Rust hf-xet (hf_hub_download), then slice locally to 1.5B DNA tokens (~9B bp).
    Much faster and more resilient than HTTP-206 row-by-row streaming.
    """
    out_dir = data_dir / "datasets" / "phase0" / "finedna_mid_1.5b"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_raw_dir = out_dir / "_raw_cache"
    tmp_raw_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.json"

    target_tokens = 1_500_000_000
    chars_per_token = 6.0  # 6-mer DNA tokenization (~6 bp/token)
    rows_per_shard = 10_000

    dna_folders = [
        "mid/dna_eukaryote_fungi",
        "mid/dna_eukaryote_protozoa",
        "mid/dna_eukaryote_plant",
        "mid/dna_eukaryote_invertebrate",
        "mid/dna_eukaryote_vertebrate_mammalian",
        "mid/dna_eukaryote_vertebrate_other",
        "mid/dna_mrna",
        "mid/dna_mrna_splice",
        "mid/dna_prokaryote",
    ]

    tokens_so_far = 0
    rows_so_far = 0
    shard_idx = 0
    used_raw_files: set[str] = set()
    if progress_file.exists():
        state = json.loads(progress_file.read_text(encoding="utf-8"))
        tokens_so_far = int(state.get("tokens_so_far", 0))
        rows_so_far = int(state.get("rows_so_far", 0))
        shard_idx = int(state.get("shard_idx", 0))
        used_raw_files = set(state.get("used_raw_files", []))
        LOG.info(
            "Resuming FineDNA fast-shard build from shard=%d, rows=%d, tokens=%d / %d",
            shard_idx,
            rows_so_far,
            tokens_so_far,
            target_tokens,
        )

    if tokens_so_far >= target_tokens:
        shutil.rmtree(tmp_raw_dir, ignore_errors=True)
        return

    api = HfApi()
    folder_files: dict[str, list[str]] = {}
    for folder in dna_folders:
        entries = list(api.list_repo_tree("HuggingFaceBio/FineDNA", path_in_repo=folder, repo_type="dataset"))
        parquets = sorted(e.path for e in entries if getattr(e, "path", "").endswith(".parquet"))
        if parquets:
            folder_files[folder] = parquets
            LOG.info("  %s: %d parquet shard(s) available", folder, len(parquets))

    # If resuming after earlier streaming wrote shards from train-00000.parquet, start at file index 1
    # when multiple shards exist to avoid duplicate rows, otherwise start at index 0.
    start_file_idx = 1 if (shard_idx > 0 and not used_raw_files) else 0
    buf: list[dict] = []

    def flush_shard() -> None:
        nonlocal shard_idx, buf
        if not buf:
            return
        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        tmp_path = out_dir / f"shard_{shard_idx:05d}.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(buf), tmp_path, compression="zstd")
        tmp_path.replace(shard_path)
        shard_idx += 1
        buf = []
        progress_file.write_text(
            json.dumps(
                {
                    "repo_id": "HuggingFaceBio/FineDNA",
                    "configs": list(folder_files.keys()),
                    "tokens_so_far": tokens_so_far,
                    "rows_so_far": rows_so_far,
                    "shard_idx": shard_idx,
                    "target_tokens": target_tokens,
                    "used_raw_files": sorted(used_raw_files),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Round-robin across file_idx (1, 2, 3...) and the 9 DNA folders
    max_rounds = max((len(v) for v in folder_files.values()), default=0)
    round_indices = list(range(start_file_idx, max_rounds)) + (list(range(0, start_file_idx)) if start_file_idx > 0 else [])

    for fidx in round_indices:
        if tokens_so_far >= target_tokens:
            break
        for folder, parquets in folder_files.items():
            if tokens_so_far >= target_tokens:
                break
            if fidx >= len(parquets):
                continue
            rel_path = parquets[fidx]
            if rel_path in used_raw_files:
                continue

            cfg_name = folder.replace("/", "_")
            LOG.info(
                "Fetching raw FineDNA parquet via hf-xet: %s (progress %.2fB / 1.50B tok)",
                rel_path,
                tokens_so_far / 1e9,
            )
            local_pq = None
            last_pq_err: Exception | None = None
            for attempt in range(1, 6):
                try:
                    local_pq = hf_hub_download(
                        repo_id="HuggingFaceBio/FineDNA",
                        repo_type="dataset",
                        filename=rel_path,
                        local_dir=str(tmp_raw_dir),
                    )
                    break
                except Exception as exc:
                    last_pq_err = exc
                    wait = min(45, 3 * attempt)
                    LOG.warning("FineDNA hf_hub_download retry %d/5 for %s: %s (sleep %ds)", attempt, rel_path, exc, wait)
                    time.sleep(wait)
            if local_pq is None:
                raise RuntimeError(f"Failed to download {rel_path}: {last_pq_err}")
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    if tokens_so_far >= target_tokens:
                        break
                    text = _extract_text_for_length(row)
                    if not text:
                        continue
                    est_toks = max(1, int(len(text) / chars_per_token))
                    meta = {k: v for k, v in row.items() if v is not text}
                    buf.append(
                        {
                            "source_config": cfg_name,
                            "text": text,
                            "meta_json": json.dumps(meta, ensure_ascii=False, default=str),
                        }
                    )
                    rows_so_far += 1
                    tokens_so_far += est_toks
                    if len(buf) >= rows_per_shard:
                        flush_shard()
                if tokens_so_far >= target_tokens:
                    break

            used_raw_files.add(rel_path)
            flush_shard()
            # Delete processed raw file to keep disk lean
            try:
                Path(local_pq).unlink(missing_ok=True)
            except OSError:
                pass

    flush_shard()
    shutil.rmtree(tmp_raw_dir, ignore_errors=True)
    LOG.info(
        "Completed FineDNA fast-shard build -> %s: %d shards, %d rows, ~%d tokens",
        out_dir,
        shard_idx,
        rows_so_far,
        tokens_so_far,
    )


def task_qwen4_35b_a3b_fp8(data_dir: Path) -> None:
    local_dir = data_dir / "models" / "base" / "Qwen4-35B-A3B-FP8"
    source = os.environ.get("QWEN_SOURCE", "hf").lower()
    if source == "modelscope":
        try:
            LOG.info("Trying ModelScope source for Qwen/Qwen4-35B-A3B-FP8 (auto-fallback to HF on failure)")
            download_modelscope_model(
                repo_id="Qwen/Qwen4-35B-A3B-FP8",
                local_dir=local_dir,
                max_workers=6,
            )
            return
        except Exception as exc:
            LOG.warning("ModelScope failed (%s); falling back to Hugging Face snapshot_download...", exc)

    download_hf_model(
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        local_dir=local_dir,
        max_workers=4,
        retries=30,
    )


def task_encoder_nt_v2_500m(data_dir: Path) -> None:
    download_hf_model(
        repo_id="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        local_dir=data_dir / "models" / "encoders" / "nucleotide-transformer-v2-500m-multi-species",
    )


def task_encoder_esmc_600m(data_dir: Path) -> None:
    download_hf_model(
        repo_id="biohub/ESMC-600M",
        local_dir=data_dir / "models" / "encoders" / "ESMC-600M",
    )


def task_encoder_unimol(data_dir: Path) -> None:
    download_hf_model(
        repo_id="dptech/Uni-Mol-Models",
        local_dir=data_dir / "models" / "encoders" / "Uni-Mol-Models",
        allow_patterns=[
            "README.md",
            "*mol_pre_no_h*",
            "*pocket_pre*",
            "*mol.dict.txt",
            "*pocket.dict.txt",
            "*.json",
        ],
    )


def task_finedna_sft_mix(data_dir: Path) -> None:
    download_hf_dataset_full(
        repo_id="HuggingFaceBio/FineDNA",
        config_name="sft_mix",
        local_dir=data_dir / "datasets" / "phase1" / "finedna_sft_mix",
    )


def task_finedna_rl_mix(data_dir: Path) -> None:
    download_hf_dataset_full(
        repo_id="HuggingFaceBio/FineDNA",
        config_name="rl_mix",
        local_dir=data_dir / "datasets" / "phase1" / "finedna_rl_mix",
    )


def task_wanglab_kegg(data_dir: Path) -> None:
    download_hf_dataset_full("wanglab/kegg", data_dir / "datasets" / "phase1" / "wanglab_kegg")


def task_wanglab_vep_coding(data_dir: Path) -> None:
    download_hf_dataset_full(
        "wanglab/variant_effect_coding",
        data_dir / "datasets" / "phase1" / "wanglab_vep_coding",
    )


def task_wanglab_vep_non_snv(data_dir: Path) -> None:
    download_hf_dataset_full(
        "wanglab/variant_effect_non_snv",
        data_dir / "datasets" / "phase1" / "wanglab_vep_non_snv",
    )


def task_bioreason_pro_sft(data_dir: Path) -> None:
    download_hf_dataset_full(
        "wanglab/bioreason-pro-sft-reasoning-data",
        data_dir / "datasets" / "phase1" / "bioreason_pro_sft",
    )


def task_bioreason_pro_rl(data_dir: Path) -> None:
    download_hf_dataset_full(
        "wanglab/bioreason-pro-rl-reasoning-data",
        data_dir / "datasets" / "phase1" / "bioreason_pro_rl",
    )


def task_bioreason_pro_test(data_dir: Path) -> None:
    download_hf_dataset_full(
        "wanglab/bioreason-pro-test-data",
        data_dir / "datasets" / "phase1" / "bioreason_pro_test",
    )


def task_mol_instructions(data_dir: Path) -> None:
    out_dir = data_dir / "datasets" / "phase1" / "mol_instructions"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Mol-Instructions ships raw JSON archives in the HF dataset repo; snapshot_download avoids script issues
    LOG.info("Downloading HF dataset snapshot zjunlp/Mol-Instructions -> %s", out_dir)
    snapshot_download(
        repo_id="zjunlp/Mol-Instructions",
        repo_type="dataset",
        local_dir=str(out_dir),
        max_workers=6,
    )


def task_binding_affinity(data_dir: Path) -> None:
    download_hf_dataset_full(
        "jglaser/binding_affinity",
        data_dir / "datasets" / "phase1" / "binding_affinity",
    )


def task_tdc_datasets(data_dir: Path) -> None:
    out_dir = data_dir / "datasets" / "phase1" / "tdc"
    out_dir.mkdir(parents=True, exist_ok=True)

    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    tdc_script = f"""
import os
from pathlib import Path
from tdc.multi_pred import DTI
from tdc.single_pred import ADME, Tox

out = Path({str(out_dir)!r})
dti_dir = out / "dti"
admet_dir = out / "admet"
dti_dir.mkdir(parents=True, exist_ok=True)
admet_dir.mkdir(parents=True, exist_ok=True)

for name in ["BindingDB_Kd", "BindingDB_Ki", "BindingDB_IC50"]:
    print(f"[TDC] Fetching DTI {{name}}...", flush=True)
    data = DTI(name=name, path=str(dti_dir))
    df = data.get_data()
    df.to_parquet(dti_dir / f"{{name}}.parquet", index=False)

adme_names = ["Caco2_Wang", "BBB_Martins", "CYP2D6_Veith", "CYP3A4_Veith", "Half_Life_Obach", "Clearance_Hepatocyte_AZ"]
for name in adme_names:
    print(f"[TDC] Fetching ADME {{name}}...", flush=True)
    data = ADME(name=name, path=str(admet_dir))
    data.get_data().to_parquet(admet_dir / f"{{name}}.parquet", index=False)

tox_names = ["hERG", "AMES", "DILI", "LD50_Zhu", "ClinTox"]
for name in tox_names:
    print(f"[TDC] Fetching Tox {{name}}...", flush=True)
    data = Tox(name=name, path=str(admet_dir))
    data.get_data().to_parquet(admet_dir / f"{{name}}.parquet", index=False)

print("[TDC] All TDC datasets downloaded successfully.", flush=True)
"""
    # Run in an isolated uv environment (Python 3.11 + setuptools<81 + pyarrow<19 for numpy 1.26 compatibility)
    cmd = [
        uv_bin,
        "run",
        "--python",
        "3.11",
        "--with",
        "setuptools<81",
        "--with",
        "PyTDC",
        "--with",
        "pyarrow<19",
        "python",
        "-c",
        tdc_script,
    ]
    LOG.info("Running isolated PyTDC download via uv: %s", " ".join(cmd[:7]))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        for line in proc.stdout.strip().splitlines():
            LOG.info("  [PyTDC] %s", line)
    if proc.returncode != 0:
        if proc.stderr:
            LOG.error("  [PyTDC stderr]\n%s", proc.stderr[-2000:])
        raise RuntimeError(f"PyTDC download failed with exit code {proc.returncode}")


def task_uniprot_sprot(data_dir: Path) -> None:
    download_http_resumable(
        urls=[
            "https://ftp.ebi.ac.uk/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
            "https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
            "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
        ],
        dest_path=data_dir / "datasets" / "phase1" / "uniprot" / "uniprot_sprot.fasta.gz",
    )


def task_clinvar_summary(data_dir: Path) -> None:
    download_http_resumable(
        urls=[
            "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz",
        ],
        dest_path=data_dir / "datasets" / "phase1" / "clinvar" / "variant_summary.txt.gz",
    )


def task_pharmgkb_clinical(data_dir: Path) -> None:
    download_http_resumable(
        urls=[
            "https://api.clinpgx.org/v1/download/file/data/clinicalAnnotations.zip",
            "https://api.pharmgkb.org/v1/download/file/data/clinicalAnnotations.zip",
        ],
        dest_path=data_dir / "datasets" / "phase1" / "pharmgkb" / "clinicalAnnotations.zip",
    )


def task_eval_lab_bench(data_dir: Path) -> None:
    out_dir = data_dir / "datasets" / "eval" / "lab_bench"
    configs = get_dataset_config_names("futurehouse/lab-bench")
    LOG.info("Downloading futurehouse/lab-bench configs: %s", configs)
    for cfg in configs:
        download_hf_dataset_full("futurehouse/lab-bench", out_dir / cfg, config_name=cfg)


def task_eval_mmlu_pro(data_dir: Path) -> None:
    download_hf_dataset_full("TIGER-Lab/MMLU-Pro", data_dir / "datasets" / "eval" / "mmlu_pro")


ALL_TASKS: list[TaskSpec] = [
    # Phase 0 (~62 GB) — fast streaming samples first, then 60 GB FP8 base model
    TaskSpec("fineweb_edu_200m", "phase0", "FineWeb-Edu 200M English replay (streaming)", task_fineweb_edu_200m),
    TaskSpec("finedna_mid_1_5b", "phase0", "FineDNA mid_* 1.5B DNA tokens (streaming)", task_finedna_mid_1_5b),
    TaskSpec("qwen4_35b_a3b_fp8", "phase0", "Qwen/Qwen4-35B-A3B-FP8 (~60 GB)", task_qwen4_35b_a3b_fp8),
    # Phase 1 Encoders (~2.5 GB)
    TaskSpec("encoder_nt_v2_500m", "phase1", "DNA Encoder: Nucleotide Transformer v2 500M", task_encoder_nt_v2_500m),
    TaskSpec("encoder_esmc_600m", "phase1", "AA Encoder: biohub/ESMC-600M", task_encoder_esmc_600m),
    TaskSpec("encoder_unimol", "phase1", "Small-Mol Encoder: dptech/Uni-Mol-Models", task_encoder_unimol),
    # Phase 1 SFT / RL / Cross-Modal Datasets (<10 GB)
    TaskSpec("finedna_sft_mix", "phase1", "FineDNA sft_mix (~204k)", task_finedna_sft_mix),
    TaskSpec("finedna_rl_mix", "phase1", "FineDNA rl_mix (~98k)", task_finedna_rl_mix),
    TaskSpec("wanglab_kegg", "phase1", "BioReason KEGG disease pathways", task_wanglab_kegg),
    TaskSpec("wanglab_vep_coding", "phase1", "BioReason VEP coding variants", task_wanglab_vep_coding),
    TaskSpec("wanglab_vep_non_snv", "phase1", "BioReason VEP non-SNV/indel variants", task_wanglab_vep_non_snv),
    TaskSpec("bioreason_pro_sft", "phase1", "BioReason-Pro SFT protein reasoning traces", task_bioreason_pro_sft),
    TaskSpec("bioreason_pro_rl", "phase1", "BioReason-Pro RL protein GO prompts", task_bioreason_pro_rl),
    TaskSpec("bioreason_pro_test", "phase1", "BioReason-Pro held-out test set", task_bioreason_pro_test),
    TaskSpec("mol_instructions", "phase1", "zjunlp/Mol-Instructions snapshot", task_mol_instructions),
    TaskSpec("binding_affinity", "phase1", "BindingDB HF (jglaser/binding_affinity)", task_binding_affinity),
    TaskSpec("tdc_datasets", "phase1", "PyTDC BindingDB + ADMET datasets", task_tdc_datasets),
    TaskSpec("uniprot_sprot", "phase1", "UniProt Swiss-Prot FASTA", task_uniprot_sprot),
    TaskSpec("clinvar_summary", "phase1", "NCBI ClinVar variant_summary.txt.gz", task_clinvar_summary),
    TaskSpec("pharmgkb_clinical", "phase1", "PharmGKB/ClinPGx clinicalAnnotations.zip", task_pharmgkb_clinical),
    TaskSpec("eval_lab_bench", "phase1", "Eval: futurehouse/lab-bench", task_eval_lab_bench),
    TaskSpec("eval_mmlu_pro", "phase1", "Eval: TIGER-Lab/MMLU-Pro", task_eval_mmlu_pro),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download Tumbleweed-X Phase 0 & Phase 1 assets.")
    p.add_argument("--phase", choices=["phase0", "phase1", "all"], default="all")
    p.add_argument("--only", nargs="+", help="Run only specific task ID(s)")
    p.add_argument("--skip", nargs="+", default=[], help="Skip specific task ID(s)")
    p.add_argument("--force", action="store_true", help="Re-run tasks even if .done marker exists")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="Target data directory")
    p.add_argument("--log-file", type=Path, default=Path("logs/download.log"), help="Log output file")
    p.add_argument("--list", action="store_true", help="List available tasks and exit")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        for t in ALL_TASKS:
            print(f"[{t.phase}] {t.task_id:24s} - {t.description}")
        return 0

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_file.resolve())

    for note in _ENV_SANITIZE_NOTES:
        LOG.warning("Env sanitize: %s", note)

    # Disk space check
    usage = shutil.disk_usage(data_dir)
    free_gb = usage.free / (1024**3)
    LOG.info("Target data directory: %s (%.1f GB free)", data_dir, free_gb)
    if free_gb < 100 and args.phase in ("phase0", "all") and not args.only:
        LOG.warning("Low disk space (<100 GB free). Proceeding with caution...")

    selected = []
    for t in ALL_TASKS:
        if args.only:
            if t.task_id in args.only:
                selected.append(t)
        else:
            if (args.phase == "all" or t.phase == args.phase) and t.task_id not in args.skip:
                selected.append(t)

    if not selected:
        LOG.error("No tasks matched selection.")
        return 1

    LOG.info("Queued %d download task(s): %s", len(selected), [t.task_id for t in selected])
    results: dict[str, dict] = {}
    failed: list[str] = []

    for i, task in enumerate(selected, start=1):
        marker = done_marker(data_dir, task.task_id)
        if marker.exists() and not args.force:
            LOG.info("[%d/%d] SKIP (already done): %s", i, len(selected), task.task_id)
            results[task.task_id] = {"status": "skipped", "phase": task.phase}
            continue

        LOG.info("=" * 72)
        LOG.info("[%d/%d] START %s (%s): %s", i, len(selected), task.task_id, task.phase, task.description)
        t0 = time.time()
        try:
            task.fn(data_dir)
            elapsed = time.time() - t0
            mark_done(data_dir, task.task_id, {"elapsed_sec": round(elapsed, 1)})
            LOG.info("[%d/%d] DONE  %s in %.1fs", i, len(selected), task.task_id, elapsed)
            results[task.task_id] = {"status": "ok", "phase": task.phase, "elapsed_sec": round(elapsed, 1)}
        except Exception as exc:
            elapsed = time.time() - t0
            LOG.exception("[%d/%d] FAIL  %s after %.1fs: %s", i, len(selected), task.task_id, elapsed, exc)
            results[task.task_id] = {
                "status": "failed",
                "phase": task.phase,
                "elapsed_sec": round(elapsed, 1),
                "error": str(exc),
            }
            failed.append(task.task_id)

    report_path = data_dir / "download_report.json"
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    LOG.info("=" * 72)
    LOG.info("Download summary written to %s", report_path)
    ok_cnt = sum(1 for r in results.values() if r["status"] in ("ok", "skipped"))
    LOG.info("Succeeded/Skipped: %d / %d | Failed: %d (%s)", ok_cnt, len(selected), len(failed), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
