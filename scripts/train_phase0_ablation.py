#!/usr/bin/env python3
"""
Tumbleweed-X Phase 0 Bio-Engram A/B/C Ablation CLI.

Examples:
  # 1. Local RTX 5090 smoke test (genuine 4-layer Qwen4MoE + real FineDNA/FineWeb-Edu shards):
  python scripts/train_phase0_ablation.py --smoke-test --group C --max-steps 4 --swanlab-mode disabled

  # 2. Full Colab H100 80GB High-RAM ablation (Group A / B / C, 500M tokens each, SwanLab cloud):
  python scripts/train_phase0_ablation.py \\
      --group C \\
      --model-dir data/models/base/Qwen4-35B-A3B-FP8 \\
      --dna-dir data/datasets/phase0/finedna_mid_1.5b \\
      --text-dir data/datasets/phase0/fineweb_edu_200m \\
      --output-dir runs/phase0_group_C \\
      --max-tokens 500000000 \\
      --seq-len 2048 --micro-batch-size 2 --grad-accum 16 \\
      --save-every-minutes 20 \\
      --swanlab-project tumbleweed-x --swanlab-mode cloud
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from tumbleweed.phase0_trainer import Phase0TrainConfig, run_phase0_ablation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tumbleweed-X Phase 0 Bio-Engram Ablation Trainer")
    p.add_argument("--group", choices=["A", "B", "C"], default="C", help="Ablation group: A=No Bio-Engram, B=Plain, C=Canonical RC")
    p.add_argument("--model-dir", default="data/models/base/Qwen4-35B-A3B-FP8", help="Path to Qwen4-35B-A3B-FP8 checkpoint")
    p.add_argument("--dna-dir", default="data/datasets/phase0/finedna_mid_1.5b", help="FineDNA Parquet shard directory")
    p.add_argument("--text-dir", default="data/datasets/phase0/fineweb_edu_200m", help="FineWeb-Edu Parquet shard directory")
    p.add_argument("--output-dir", default=None, help="Output directory (defaults to runs/phase0_group_<GROUP>)")
    p.add_argument("--smoke-test", action="store_true", help="Use genuine 4-layer Qwen4MoE for fast local GPU/CPU verification")

    # Token budget & batching
    p.add_argument("--max-tokens", type=int, default=500_000_000, help="Target training tokens (default 500M for Phase 0 ablation)")
    p.add_argument("--max-steps", type=int, default=None, help="Explicit optimizer step limit (overrides --max-tokens)")
    p.add_argument("--seq-len", type=int, default=2048, help="Packed sequence length")
    p.add_argument("--micro-batch-size", type=int, default=2, help="Per-GPU micro batch size")
    p.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")

    # Data & augmentations
    p.add_argument("--dna-ratio", type=float, default=0.85, help="Fraction of packed documents from DNA (rest English replay)")
    p.add_argument("--dna-rc-aug-prob", type=float, default=0.5, help="Reverse-complement augmentation probability on DNA train docs")
    p.add_argument("--no-dna-random-phase", action="store_true", help="Disable 0..5 bp random DNA 6-mer phase augmentation")
    p.add_argument("--strip-dna-metadata", action="store_true", help="Strip leading FineDNA taxonomy/region metadata tags")
    p.add_argument("--max-dna-shards", type=int, default=None, help="Optional cap on DNA shards (evenly spaced across domains)")
    p.add_argument("--max-text-shards", type=int, default=None, help="Optional cap on English shards")

    # Bio-Engram & LoRA
    p.add_argument("--buckets-per-head", type=int, default=125_003, help="Prime buckets per Bio-Engram hash head (~256M params at 125003)")
    p.add_argument("--lora-r", type=int, default=32, help="LoRA rank on Attention + Shared Expert")
    p.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--no-activation-checkpointing", action="store_true", help="Disable activation/gradient checkpointing")

    # Optimizer & LR
    p.add_argument("--optim", choices=["adamw", "adamw_8bit"], default="adamw", help="Optimizer (adamw_8bit saves ~8GB VRAM if bitsandbytes installed)")
    p.add_argument("--lr-engram", type=float, default=5e-4, help="Learning rate for CanonicalBioEngram")
    p.add_argument("--lr-embed", type=float, default=3e-4, help="Learning rate for new Bio vocab rows in embed_tokens & lm_head")
    p.add_argument("--lr-lora", type=float, default=5e-5, help="Learning rate for Attention + Shared-Expert LoRA")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay for matrix projections (always 0.0 on embeddings & table)")
    p.add_argument("--warmup-ratio", type=float, default=0.05, help="Linear warmup fraction")
    p.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor ratio")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    p.add_argument("--loss-chunk-tokens", type=int, default=1024, help="Chunk size for FP32 cross-entropy memory reduction")

    # Eval / checkpoint / Colab persistence
    p.add_argument("--eval-every-steps", type=int, default=100, help="Gate 0 evaluation interval in optimizer steps")
    p.add_argument("--eval-dna-windows", type=int, default=16, help="Number of held-out DNA windows for eval/dna_ppl")
    p.add_argument("--eval-rc-pairs", type=int, default=16, help="Number of held-out fwd/revcomp DNA pairs for RC consistency eval")
    p.add_argument("--eval-text-windows", type=int, default=16, help="Number of held-out English windows for anti-forgetting eval")
    p.add_argument("--log-every-steps", type=int, default=10, help="Logging cadence")
    p.add_argument("--save-every-steps", type=int, default=250, help="Step-based checkpoint cadence")
    p.add_argument("--save-every-minutes", type=float, default=20.0, help="Wall-clock checkpoint cadence (Colab preemption safety)")
    p.add_argument("--resume-from", default=None, help="Checkpoint directory to resume from")
    p.add_argument("--drive-backup-dir", default=None, help="Optional Google Drive mirror directory for checkpoints")
    p.add_argument("--hf-push-repo", default=None, help="Optional private HF Hub repo for automatic delta checkpoint upload")

    # SwanLab tracking
    p.add_argument("--swanlab-project", default="tumbleweed-x", help="SwanLab project name")
    p.add_argument("--swanlab-mode", choices=["cloud", "offline", "local", "disabled"], default="cloud", help="SwanLab logging mode")
    p.add_argument("--exp-name", default=None, help="Custom SwanLab experiment name")
    p.add_argument("--seed", type=int, default=20261216, help="Random seed")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    out_dir = args.output_dir or f"runs/phase0_group_{args.group}"

    # Sensible smoke-test defaults when user didn't override seq-len/eval/steps
    seq_len = args.seq_len
    grad_accum = args.grad_accum
    max_steps = args.max_steps
    eval_dna = args.eval_dna_windows
    eval_rc = args.eval_rc_pairs
    eval_txt = args.eval_text_windows
    if args.smoke_test:
        if max_steps is None:
            max_steps = 4
        if seq_len == 2048:
            seq_len = 256
        if grad_accum == 16:
            grad_accum = 2
        if eval_dna == 16:
            eval_dna = 2
        if eval_rc == 16:
            eval_rc = 2
        if eval_txt == 16:
            eval_txt = 2

    cfg = Phase0TrainConfig(
        group=args.group,
        model_dir=args.model_dir,
        dna_dir=args.dna_dir,
        text_dir=args.text_dir,
        output_dir=out_dir,
        smoke_test=args.smoke_test,
        max_tokens=args.max_tokens,
        max_steps=max_steps,
        seq_len=seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum=grad_accum,
        dna_ratio=args.dna_ratio,
        dna_random_phase=not args.no_dna_random_phase,
        dna_rc_aug_prob=args.dna_rc_aug_prob,
        include_dna_metadata=not args.strip_dna_metadata,
        max_dna_shards=args.max_dna_shards,
        max_text_shards=args.max_text_shards,
        buckets_per_head=args.buckets_per_head,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        enable_activation_checkpointing=not args.no_activation_checkpointing,
        optim=args.optim,
        lr_engram=args.lr_engram,
        lr_embed=args.lr_embed,
        lr_lora=args.lr_lora,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
        grad_clip=args.grad_clip,
        loss_chunk_tokens=args.loss_chunk_tokens,
        eval_every_steps=args.eval_every_steps,
        eval_dna_windows=eval_dna,
        eval_rc_pairs=eval_rc,
        eval_text_windows=eval_txt,
        log_every_steps=args.log_every_steps,
        save_every_steps=args.save_every_steps,
        save_every_minutes=args.save_every_minutes,
        resume_from=args.resume_from,
        drive_backup_dir=args.drive_backup_dir,
        hf_push_repo=args.hf_push_repo,
        swanlab_project=args.swanlab_project,
        swanlab_mode=args.swanlab_mode,
        exp_name=args.exp_name,
        seed=args.seed,
    )

    summary = run_phase0_ablation(cfg)
    print("\n=== Phase 0 Ablation Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
