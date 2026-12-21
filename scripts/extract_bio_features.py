#!/usr/bin/env python3
"""
Phase 1 & Phase 2 Offline Omni-Bio Encoder Feature Extraction CLI.

Extracts ragged-packed BF16 representations from the three frozen bio encoders:
  - `aa`  : biohub/ESMC-600M (`D=1152`, max_vecs=128)
  - `mol` : DP Tech Uni-Mol `mol_pre_no_h_220816.pt` (`D=512`, max_vecs=64, 3D ETKDGv3 + 2D fallback)
  - `dna` : InstaDeepAI/nucleotide-transformer-v2-500m-multi-species (`D=1024`, max_vecs=128)

Features:
  - Content-addressed global deduplication (`sha256(modality:canonical_seq)`).
  - Tier-1 (`core`) shards always run before Tier-2 (`phase2`) shards.
  - Resumable at shard granularity across Colab L4 VM recycles (via local dir or private HF dataset repo).
  - Optional `--evict-after-upload` deletes local `.safetensors` shards after verified HF upload
    so a 235 GB Colab L4 disk can extract 350+ GB of features without ever running out of disk.
  - SwanLab progress & throughput tracking (`--swanlab-project tumbleweed-x`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import torch

from tumbleweed.bio_encoders import (
    ESMCProteinEncoder,
    NTv2DNAEncoder,
    PurePyTorchUniMolEncoder,
)
from tumbleweed.feature_bank import build_modality_manifest, write_feature_shard


def _ensure_hf_dataset_repo(repo_id: str) -> object:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    return api


def _list_remote_done_shards(api: object, repo_id: str, modality: str, tier: str) -> set[int]:
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    pat_st = re.compile(rf"^features/{modality}/{tier}/shard_(\d+)\.safetensors$")
    pat_idx = re.compile(rf"^features/{modality}/{tier}/shard_(\d+)\.index\.parquet$")
    st_ids = {int(m.group(1)) for f in files if (m := pat_st.match(f))}
    idx_ids = {int(m.group(1)) for f in files if (m := pat_idx.match(f))}
    return st_ids & idx_ids


def _list_local_done_shards(output_dir: Path, modality: str, tier: str) -> set[int]:
    mod_dir = output_dir / "features" / modality / tier
    if not mod_dir.is_dir():
        return set()
    st_ids = {int(p.stem.split("_")[1]) for p in mod_dir.glob("shard_*.safetensors")}
    idx_ids = {int(p.name.split(".")[0].split("_")[1]) for p in mod_dir.glob("shard_*.index.parquet")}
    return st_ids & idx_ids


def _upload_file_with_retry(api: object, local_path: Path, path_in_repo: str, repo_id: str, msg: str) -> None:
    for attempt in range(1, 5):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=msg,
            )
            return
        except Exception as exc:
            if attempt == 4:
                raise
            wait_s = 15 * attempt
            print(f"[HF-RETRY {attempt}/4] {path_in_repo} failed ({exc}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)


def _init_swanlab(args: argparse.Namespace, modality: str):
    if args.swanlab_mode == "disabled":
        return None
    try:
        import swanlab

        return swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"phase1-extract-{modality}-{args.tier}",
            mode=args.swanlab_mode,
            config={
                "modality": modality,
                "tier": args.tier,
                "shard_size": args.shard_size,
                "max_vecs": args.max_vecs,
                "max_tokens_per_batch": args.max_tokens_per_batch,
                "hf_push_repo": args.hf_push_repo or "",
            },
        )
    except Exception as exc:
        print(f"[WARN] SwanLab init skipped ({exc}); continuing without tracking.", flush=True)
        return None


def extract_one_modality_tier(
    modality: str,
    tier: str,
    args: argparse.Namespace,
    hf_api: object | None,
) -> dict:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{modality}_{tier}_manifest.parquet"

    # 1. Load or build deterministic manifest (try pulling cached manifest from HF first!)
    if not manifest_path.is_file() and hf_api is not None and args.hf_push_repo:
        try:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(
                repo_id=args.hf_push_repo,
                filename=f"manifests/{manifest_path.name}",
                repo_type="dataset",
                local_dir=str(output_dir),
            )
            print(f"[{modality.upper()}/{tier}] Downloaded cached manifest from HF: {dl}", flush=True)
        except Exception:
            pass

    if manifest_path.is_file() and not args.rebuild_manifest:
        table = pq.read_table(manifest_path)
        print(f"[{modality.upper()}/{tier}] Loaded existing manifest ({table.num_rows:,} unique items): {manifest_path}", flush=True)
    else:
        t0 = time.time()
        print(f"[{modality.upper()}/{tier}] Building deduplicated manifest...", flush=True)
        # Build with tier='all' when building phase2 so phase2 is 100% deduplicated against core!
        full_tbl = build_modality_manifest(
            modality,
            data_dir,
            tier="all" if tier == "phase2" else tier,
            phase2_dna_per_domain=args.phase2_dna_per_domain,
            num_workers=args.num_workers,
            save_path=None,
        )
        if tier in ("core", "phase2"):
            import pyarrow.compute as pc

            table = full_tbl.filter(pc.equal(full_tbl["tier"], tier))
        else:
            table = full_tbl
        pq.write_table(table, manifest_path, compression="zstd")
        print(
            f"[{modality.upper()}/{tier}] Manifest built: {table.num_rows:,} unique items in {time.time() - t0:.1f}s",
            flush=True,
        )
        if hf_api is not None and args.hf_push_repo:
            _upload_file_with_retry(
                hf_api,
                manifest_path,
                f"manifests/{manifest_path.name}",
                args.hf_push_repo,
                f"Upload {modality}/{tier} manifest ({table.num_rows} unique items)",
            )

    if args.manifest_only:
        return {"modality": modality, "tier": tier, "total_items": table.num_rows, "manifest_only": True}

    total_items = table.num_rows
    if args.max_items > 0:
        total_items = min(total_items, args.max_items)
        table = table.slice(0, total_items)

    shard_size = args.shard_size if args.shard_size > 0 else (16384 if modality == "mol" else 4096)
    max_vecs = args.max_vecs if args.max_vecs > 0 else (64 if modality == "mol" else 128)
    num_shards = (total_items + shard_size - 1) // shard_size

    done_shards = _list_local_done_shards(output_dir, modality, tier)
    if hf_api is not None and args.hf_push_repo:
        done_shards |= _list_remote_done_shards(hf_api, args.hf_push_repo, modality, tier)

    pending_shards = [sid for sid in range(num_shards) if sid not in done_shards]
    print(
        f"[{modality.upper()}/{tier}] Total={total_items:,} | Shards={num_shards} (size={shard_size}) | "
        f"Already done={len(done_shards)} | Pending={len(pending_shards)}",
        flush=True,
    )
    if not pending_shards:
        return {"modality": modality, "tier": tier, "total_items": total_items, "num_shards": num_shards, "skipped": True}

    # 2. Load frozen encoder onto GPU
    enc_root = data_dir / "models" / "encoders"
    device = args.device
    if modality == "aa":
        encoder = ESMCProteinEncoder(enc_root / "ESMC-600M", device=device)
    elif modality == "dna":
        encoder = NTv2DNAEncoder(enc_root / "nucleotide-transformer-v2-500m-multi-species", device=device)
    elif modality == "mol":
        encoder = PurePyTorchUniMolEncoder(
            enc_root / "Uni-Mol-Models",
            device=device,
            conformer_timeout_sec=args.conformer_timeout_sec,
            num_workers=args.num_workers,
        )
    else:
        raise ValueError(modality)

    run = _init_swanlab(args, f"{modality}-{tier}")
    pool = (
        ProcessPoolExecutor(max_workers=encoder.num_workers)
        if modality == "mol" and encoder.num_workers > 1
        else None
    )

    seq_hashes_all = table["seq_hash"].to_pylist()
    seqs_all = table["sequence"].to_pylist()
    raw_lens_all = table["raw_len"].to_pylist()
    tiers_all = table["tier"].to_pylist()
    sources_all = table["sources"].to_pylist()

    total_bytes_written = 0
    total_items_done = len(done_shards) * shard_size
    t_start = time.time()

    try:
        for sid in pending_shards:
            lo = sid * shard_size
            hi = min(total_items, lo + shard_size)
            sh_hashes = seq_hashes_all[lo:hi]
            sh_seqs = seqs_all[lo:hi]
            sh_lens = raw_lens_all[lo:hi]
            sh_tiers = tiers_all[lo:hi]
            sh_sources = sources_all[lo:hi]

            ts = time.time()
            coord_modes: list[int] | None = None
            if modality == "mol":
                embs, coord_modes = encoder.encode_smiles(
                    sh_seqs, max_vecs=max_vecs, max_batch_size=args.mol_batch_size, pool=pool
                )
            else:
                embs = encoder.encode_sequences(
                    sh_seqs,
                    max_vecs=max_vecs,
                    max_tokens_per_batch=args.max_tokens_per_batch,
                    max_batch_size=args.max_batch_size,
                )

            st_path, idx_path = write_feature_shard(
                output_dir,
                modality,
                sid,
                tier_subdir=tier,
                seq_hashes=sh_hashes,
                embeddings=embs,
                raw_lens=sh_lens,
                tiers=sh_tiers,
                sources=sh_sources,
                coord_modes=coord_modes,
            )
            dt = max(1e-3, time.time() - ts)
            st_mb = st_path.stat().st_size / (1024 ** 2)
            total_bytes_written += st_path.stat().st_size
            total_items_done = min(total_items, total_items_done + len(sh_seqs))
            rate = len(sh_seqs) / dt

            extra_msg = ""
            log_payload = {
                f"{modality}/shard_id": sid,
                f"{modality}/items_done": total_items_done,
                f"{modality}/seq_per_sec": rate,
                f"{modality}/shard_mb": st_mb,
                f"{modality}/cum_gb": total_bytes_written / (1024 ** 3),
            }
            if coord_modes is not None:
                pct_3d = 100.0 * sum(1 for c in coord_modes if c == 3) / max(1, len(coord_modes))
                pct_2d = 100.0 * sum(1 for c in coord_modes if c == 2) / max(1, len(coord_modes))
                extra_msg = f" | 3D={pct_3d:.1f}% 2D={pct_2d:.1f}%"
                log_payload[f"{modality}/pct_3d"] = pct_3d

            print(
                f"[{modality.upper()}] Shard {sid:05d}/{num_shards - 1:05d} ({sh_tiers[0]}) | "
                f"n={len(sh_seqs):,} | {st_mb:.1f} MiB | {rate:.1f} seq/s ({dt:.1f}s){extra_msg}",
                flush=True,
            )

            if hf_api is not None and args.hf_push_repo:
                tu = time.time()
                _upload_file_with_retry(
                    hf_api,
                    st_path,
                    f"features/{modality}/{tier}/{st_path.name}",
                    args.hf_push_repo,
                    f"Phase 1/2 {modality}/{tier} shard {sid:05d} ({len(sh_seqs)} items, {st_mb:.1f} MiB)",
                )
                _upload_file_with_retry(
                    hf_api,
                    idx_path,
                    f"features/{modality}/{tier}/{idx_path.name}",
                    args.hf_push_repo,
                    f"Phase 1/2 {modality}/{tier} shard {sid:05d} index",
                )
                print(f"  -> Uploaded {modality}/{tier}/shard_{sid:05d} to HF in {time.time() - tu:.1f}s", flush=True)
                if args.evict_after_upload:
                    st_path.unlink(missing_ok=True)

            if run is not None:
                try:
                    import swanlab

                    swanlab.log(log_payload)
                except Exception:
                    pass
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if run is not None:
            try:
                import swanlab

                swanlab.finish()
            except Exception:
                pass
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "modality": modality,
        "tier": tier,
        "total_items": total_items,
        "num_shards": num_shards,
        "shard_size": shard_size,
        "max_vecs": max_vecs,
        "bytes_written_this_run": total_bytes_written,
        "wall_time_sec": time.time() - t_start,
    }
    sum_path = output_dir / f"summary_{modality}_{tier}.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if hf_api is not None and args.hf_push_repo:
        _upload_file_with_retry(
            hf_api,
            sum_path,
            f"summaries/{sum_path.name}",
            args.hf_push_repo,
            f"Upload {modality}/{tier} extraction summary",
        )
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Offline Omni-Bio Encoder Feature Extraction (Phase 1 & 2)")
    p.add_argument("--modality", choices=["aa", "mol", "dna", "all"], default="all")
    p.add_argument("--tier", choices=["core", "phase2", "all"], default="all")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="runs/bio_features")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--shard-size", type=int, default=0, help="0 = auto (4096 AA/DNA, 16384 Mol)")
    p.add_argument("--max-vecs", type=int, default=0, help="0 = auto (128 AA/DNA, 64 Mol)")
    p.add_argument("--max-tokens-per-batch", type=int, default=16384)
    p.add_argument("--max-batch-size", type=int, default=128)
    p.add_argument("--mol-batch-size", type=int, default=128)
    p.add_argument("--phase2-dna-per-domain", type=int, default=30000)
    p.add_argument("--conformer-timeout-sec", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    p.add_argument("--max-items", type=int, default=0, help="Optional cap for smoke tests (0=unlimited)")
    p.add_argument("--manifest-only", action="store_true", help="Only build (and upload) manifests, skip GPU encoding")
    p.add_argument("--rebuild-manifest", action="store_true")
    p.add_argument("--hf-push-repo", type=str, default="", help="Private HF dataset repo for shard sync")
    p.add_argument("--evict-after-upload", action="store_true", help="Delete local .safetensors after HF upload")
    p.add_argument("--swanlab-project", type=str, default="tumbleweed-x")
    p.add_argument("--swanlab-mode", choices=["cloud", "offline", "local", "disabled"], default="cloud")
    args = p.parse_args()

    hf_api = _ensure_hf_dataset_repo(args.hf_push_repo) if args.hf_push_repo else None
    modalities = ["aa", "mol", "dna"] if args.modality == "all" else [args.modality]
    # Run ALL core modalities BEFORE phase2 modalities so all labeled/reasoning/bridge sets finish first!
    tiers = ["core", "phase2"] if args.tier == "all" else [args.tier]

    all_summaries = []
    for tier in tiers:
        for mod in modalities:
            all_summaries.append(extract_one_modality_tier(mod, tier, args, hf_api))

    print("\n=== EXTRACTION COMPLETE ===", flush=True)
    print(json.dumps(all_summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
