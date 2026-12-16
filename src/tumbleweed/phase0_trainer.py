"""
Phase 0 A/B/C Bio-Engram Ablation Trainer Core for Tumbleweed-X.

Compares three controlled configurations on identical stratified FineDNA + FineWeb-Edu streams:
  - Group A: Expanded Bio-Vocab (254,080) + Attention/Shared-Expert LoRA, NO Bio-Engram.
  - Group B: Group A + Standalone Layer-2 Plain-Hash Bio-Engram (`use_dna_canonical_rc=False`).
  - Group C: Group A + Standalone Layer-2 Canonical RC Bio-Engram (`use_dna_canonical_rc=True`).

Features:
  - Memory-efficient chunked FP32 cross-entropy (saves ~3 GB VRAM at vocab=254,080) with
    exact per-modality `train/dna_loss` and `train/text_loss` breakdown.
  - Periodic Gate 0 evaluation: `eval/dna_ppl`, `eval/dna_rc_ppl_abs_gap`, `eval/text_ppl`,
    and `eval/text_ppl_drift_pct` vs step-0 baseline.
  - SwanLab experiment tracking (`project="tumbleweed-x"`).
  - Compact trainable-only delta checkpoints (`~0.6-1.5 GB`) with time-based & step-based
    auto-saves, seamless resume, Google Drive mirroring, and optional private HF Hub sync.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data_phase0 import (
    PackedPhase0Dataset,
    Phase0EvalSets,
    build_phase0_eval_sets,
    build_stratified_splits,
)
from .qwen4_patch import (
    Phase0PatchConfig,
    Phase0PatchedBundle,
    bio_doc_ids_context,
    build_tiny_qwen4_for_smoke_test,
    load_qwen4_base_model,
    load_trainable_delta,
    patch_qwen4_for_phase0,
    save_trainable_delta,
)
from .tokenizer_bio import TumbleweedBioTokenizer
from .tracking import SwanLabConfig, SwanLabTracker
from .vocab_spec import QWEN4_BASE_VOCAB_SIZE

LOG = logging.getLogger("tumbleweed.phase0_trainer")


@dataclass
class Phase0TrainConfig:
    group: str = "C"  # "A" | "B" | "C"
    model_dir: str = "data/models/base/Qwen4-35B-A3B-FP8"
    dna_dir: str = "data/datasets/phase0/finedna_mid_1.5b"
    text_dir: str = "data/datasets/phase0/fineweb_edu_200m"
    output_dir: str = "runs/phase0_group_C"
    smoke_test: bool = False

    # Token budget / schedule
    max_tokens: int = 500_000_000
    max_steps: int | None = None
    seq_len: int = 2048
    micro_batch_size: int = 2
    grad_accum: int = 16

    # Data mixing & DNA augmentations
    dna_ratio: float = 0.85
    dna_random_phase: bool = True
    dna_rc_aug_prob: float = 0.5
    include_dna_metadata: bool = True
    max_dna_shards: int | None = None
    max_text_shards: int | None = None

    # Architecture / PEFT / Bio-Engram
    buckets_per_head: int = 125_003
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    enable_activation_checkpointing: bool = True

    # Optimizer & LR schedule
    optim: str = "adamw"  # "adamw" | "adamw_8bit"
    lr_engram: float = 5e-4
    lr_embed: float = 3e-4
    lr_lora: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    loss_chunk_tokens: int = 1024

    # Eval / logging / checkpointing
    eval_every_steps: int = 100
    eval_dna_windows: int = 16
    eval_rc_pairs: int = 16
    eval_text_windows: int = 16
    log_every_steps: int = 10
    save_every_steps: int = 250
    save_every_minutes: float = 20.0
    resume_from: str | None = None
    drive_backup_dir: str | None = None
    hf_push_repo: str | None = None

    # SwanLab tracking
    swanlab_project: str = "tumbleweed-x"
    swanlab_mode: str = "cloud"  # "cloud" | "local" | "disabled"
    exp_name: str | None = None
    seed: int = 20261216

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum * self.seq_len

    @property
    def resolved_max_steps(self) -> int:
        if self.max_steps is not None and self.max_steps > 0:
            return self.max_steps
        return max(1, math.ceil(self.max_tokens / self.tokens_per_step))


def compute_chunked_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 1024,
    base_vocab_size: int = QWEN4_BASE_VOCAB_SIZE,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Memory-efficient chunked FP32 causal cross-entropy loss on `[B, T, V]` logits.

    Avoids materializing a full `[B*T, 254080]` FP32 logits copy (~4.2 GB) by casting
    slices of `chunk_tokens` at a time, while simultaneously returning exact detached
    DNA-token (`label >= 248320`) and Text-token (`0 <= label < 248320`) mean losses.
    """
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    n_total = shift_labels.shape[0]

    total_loss_sum: torch.Tensor | None = None
    total_valid = 0
    dna_loss_sum = 0.0
    dna_valid = 0
    text_loss_sum = 0.0
    text_valid = 0

    for start in range(0, n_total, chunk_tokens):
        end = min(start + chunk_tokens, n_total)
        lbl_chunk = shift_labels[start:end]
        valid_mask = lbl_chunk != -100
        n_val = int(valid_mask.sum().item())
        if n_val == 0:
            continue

        log_chunk = shift_logits[start:end].float()
        per_tok = F.cross_entropy(log_chunk, lbl_chunk, ignore_index=-100, reduction="none")
        chunk_sum = per_tok.sum()
        total_loss_sum = chunk_sum if total_loss_sum is None else (total_loss_sum + chunk_sum)
        total_valid += n_val

        with torch.no_grad():
            is_dna = valid_mask & (lbl_chunk >= base_vocab_size)
            is_text = valid_mask & (lbl_chunk < base_vocab_size)
            n_dna = int(is_dna.sum().item())
            n_text = int(is_text.sum().item())
            if n_dna > 0:
                dna_loss_sum += float(per_tok[is_dna].sum().item())
                dna_valid += n_dna
            if n_text > 0:
                text_loss_sum += float(per_tok[is_text].sum().item())
                text_valid += n_text

    if total_loss_sum is None or total_valid == 0:
        zero = logits.sum() * 0.0
        return zero, {"loss": 0.0, "dna_loss": float("nan"), "text_loss": float("nan"), "valid_tokens": 0}

    mean_loss = total_loss_sum / total_valid
    stats = {
        "loss": float(mean_loss.detach().item()),
        "dna_loss": (dna_loss_sum / dna_valid) if dna_valid > 0 else float("nan"),
        "text_loss": (text_loss_sum / text_valid) if text_valid > 0 else float("nan"),
        "valid_tokens": total_valid,
        "dna_tokens": dna_valid,
        "text_tokens": text_valid,
    }
    return mean_loss, stats


def _compute_batch_nll(
    bundle: Phase0PatchedBundle,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    chunk_tokens: int = 1024,
) -> tuple[float, int]:
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    attn_mask = batch["attention_mask"].to(device, non_blocking=True)
    doc_ids = batch["doc_ids"].to(device, non_blocking=True)

    with bio_doc_ids_context(bundle.ple_wrapper, doc_ids):
        out = bundle.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            labels=None,
            use_cache=False,
        )
    loss_t, stats = compute_chunked_causal_lm_loss(out.logits, labels, chunk_tokens=chunk_tokens)
    n_tok = int(stats["valid_tokens"])
    return float(loss_t.detach().item()) * n_tok, n_tok


@torch.no_grad()
def evaluate_gate0(
    bundle: Phase0PatchedBundle,
    eval_sets: Phase0EvalSets,
    device: torch.device,
    *,
    step0_text_ppl: float | None = None,
    chunk_tokens: int = 1024,
) -> dict[str, float]:
    """
    Run all three Gate 0 metrics identically across Groups A / B / C:
      1. `eval/dna_ppl` & `eval/dna_loss`
      2. `eval/dna_rc_fwd_ppl`, `eval/dna_rc_rev_ppl`, `eval/dna_rc_ppl_abs_gap`, `eval/dna_rc_loss_abs_gap`
      3. `eval/text_ppl`, `eval/text_loss`, & `eval/text_ppl_drift_pct`
    """
    was_training = bundle.model.training
    bundle.model.eval()
    try:
        # 1. Held-out stratified DNA PPL
        dna_nll, dna_tok = 0.0, 0
        for b in eval_sets.dna_batches:
            nll, nt = _compute_batch_nll(bundle, b, device, chunk_tokens=chunk_tokens)
            dna_nll += nll
            dna_tok += nt
        dna_loss = dna_nll / max(1, dna_tok)
        dna_ppl = math.exp(min(dna_loss, 50.0))

        # 2. Paired forward vs reverse-complement strand symmetry
        fwd_nll, fwd_tok = 0.0, 0
        rev_nll, rev_tok = 0.0, 0
        pair_loss_gaps: list[float] = []
        pair_ppl_gaps: list[float] = []
        for fwd_b, rev_b in eval_sets.dna_rc_pairs:
            fnll, fnt = _compute_batch_nll(bundle, fwd_b, device, chunk_tokens=chunk_tokens)
            rnll, rnt = _compute_batch_nll(bundle, rev_b, device, chunk_tokens=chunk_tokens)
            fwd_nll += fnll
            fwd_tok += fnt
            rev_nll += rnll
            rev_tok += rnt
            if fnt > 0 and rnt > 0:
                fl = fnll / fnt
                rl = rnll / rnt
                pair_loss_gaps.append(abs(fl - rl))
                pair_ppl_gaps.append(abs(math.exp(min(fl, 50.0)) - math.exp(min(rl, 50.0))))

        rc_fwd_ppl = math.exp(min(fwd_nll / max(1, fwd_tok), 50.0))
        rc_rev_ppl = math.exp(min(rev_nll / max(1, rev_tok), 50.0))
        rc_loss_abs_gap = sum(pair_loss_gaps) / max(1, len(pair_loss_gaps))
        rc_ppl_abs_gap = sum(pair_ppl_gaps) / max(1, len(pair_ppl_gaps))

        # 3. English anti-forgetting PPL
        txt_nll, txt_tok = 0.0, 0
        for b in eval_sets.text_batches:
            nll, nt = _compute_batch_nll(bundle, b, device, chunk_tokens=chunk_tokens)
            txt_nll += nll
            txt_tok += nt
        text_loss = txt_nll / max(1, txt_tok)
        text_ppl = math.exp(min(text_loss, 50.0))

        metrics = {
            "eval/dna_loss": dna_loss,
            "eval/dna_ppl": dna_ppl,
            "eval/dna_rc_fwd_ppl": rc_fwd_ppl,
            "eval/dna_rc_rev_ppl": rc_rev_ppl,
            "eval/dna_rc_loss_abs_gap": rc_loss_abs_gap,
            "eval/dna_rc_ppl_abs_gap": rc_ppl_abs_gap,
            "eval/text_loss": text_loss,
            "eval/text_ppl": text_ppl,
        }
        if step0_text_ppl is not None and step0_text_ppl > 0:
            metrics["eval/text_ppl_drift_pct"] = 100.0 * (text_ppl - step0_text_ppl) / step0_text_ppl
        else:
            metrics["eval/text_ppl_drift_pct"] = 0.0
        return metrics
    finally:
        if was_training:
            bundle.model.train()


def build_cosine_lr_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float):
    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda


def _create_optimizer(
    param_groups: list[dict[str, Any]],
    optim_name: str,
) -> torch.optim.Optimizer:
    all_cuda = all(
        p.is_cuda for grp in param_groups for p in grp["params"]
    )
    if optim_name == "adamw_8bit":
        try:
            import bitsandbytes as bnb

            LOG.info("Using bitsandbytes AdamW8bit optimizer.")
            return bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95), eps=1e-8)
        except ImportError:
            LOG.warning("bitsandbytes not installed; falling back to PyTorch AdamW.")

    return torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=all_cuda,
    )


def save_phase0_checkpoint(
    ckpt_dir: Path,
    bundle: Phase0PatchedBundle,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state_meta: dict[str, Any],
    *,
    drive_backup_dir: str | None = None,
    hf_push_repo: str | None = None,
) -> Path:
    """Save compact trainable-only delta safetensors + trainer state + optional Drive/HF backup."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    delta_path = ckpt_dir / "trainable_delta.safetensors"
    n_tensors = save_trainable_delta(bundle.model, delta_path)
    state_path = ckpt_dir / "trainer_state.pt"
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "meta": state_meta,
        },
        state_path,
    )
    (ckpt_dir / "meta.json").write_text(json.dumps(state_meta, indent=2), encoding="utf-8")

    delta_mb = delta_path.stat().st_size / (1024 * 1024)
    LOG.info(
        "Saved Phase 0 checkpoint -> %s (%d delta tensors, %.1f MiB)",
        ckpt_dir,
        n_tensors,
        delta_mb,
    )

    if drive_backup_dir:
        try:
            dst = Path(drive_backup_dir) / ckpt_dir.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(ckpt_dir, dst)
            LOG.info("Mirrored checkpoint to Drive backup -> %s", dst)
        except Exception as exc:
            LOG.warning("Drive backup copy failed (continuing training): %s", exc)

    if hf_push_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(repo_id=hf_push_repo, private=True, exist_ok=True)
            api.upload_folder(
                folder_path=str(ckpt_dir),
                path_in_repo=f"group_{bundle.group}/{ckpt_dir.name}",
                repo_id=hf_push_repo,
                commit_message=f"Phase 0 Group {bundle.group} step {state_meta.get('step', 0)}",
            )
            LOG.info("Uploaded delta checkpoint to private HF repo %s", hf_push_repo)
        except Exception as exc:
            LOG.warning("HF Hub checkpoint upload failed (continuing training): %s", exc)

    return ckpt_dir


def load_phase0_checkpoint(
    ckpt_dir: Path,
    bundle: Phase0PatchedBundle,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> dict[str, Any]:
    delta_path = ckpt_dir / "trainable_delta.safetensors"
    state_path = ckpt_dir / "trainer_state.pt"
    if not delta_path.is_file():
        raise FileNotFoundError(f"Missing trainable_delta.safetensors in {ckpt_dir}")

    restored = load_trainable_delta(bundle.model, delta_path)
    meta: dict[str, Any] = {"step": 0, "tokens_seen": 0, "step0_text_ppl": None}
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if "meta" in state and isinstance(state["meta"], dict):
            meta.update(state["meta"])
    LOG.info(
        "Resumed Phase 0 checkpoint from %s (%d tensors restored, step=%d, tokens=%d)",
        ckpt_dir,
        restored,
        meta.get("step", 0),
        meta.get("tokens_seen", 0),
    )
    return meta


def run_phase0_ablation(cfg: Phase0TrainConfig) -> dict[str, Any]:
    """Execute a complete Phase 0 ablation run (Group A, B, or C) and return final summary."""
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    group = cfg.group.upper()
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer (always uses real Qwen4 tiktoken.model + Tumbleweed 254,080 bio spec)
    tokenizer = TumbleweedBioTokenizer(cfg.model_dir)
    assert tokenizer.verify_contiguity(), "Tokenizer contiguity check failed!"

    # 2. Load real Qwen4-35B-A3B-FP8 OR tiny 4-layer Qwen4MoE for local RTX 5090 smoke test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.smoke_test:
        LOG.info("Running in --smoke-test mode (genuine 4-layer Qwen4MoeForConditionalGeneration).")
        base_model = build_tiny_qwen4_for_smoke_test(
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            hidden_size=256,
            num_experts=8,
            seed=cfg.seed,
        )
        patch_cfg = Phase0PatchConfig(
            group=group,
            buckets_per_head=min(cfg.buckets_per_head, 2003),
            heads_per_ngram=4,
            head_dim=32,  # 8 heads * 32 = 256 == hidden_size
            lora_r=min(cfg.lora_r, 8),
            lora_alpha=min(cfg.lora_alpha, 16),
            lora_dropout=0.0,
            enable_activation_checkpointing=cfg.enable_activation_checkpointing,
            seed=cfg.seed,
        )
    else:
        base_model = load_qwen4_base_model(cfg.model_dir, device_map="auto", dtype=torch.bfloat16)
        patch_cfg = Phase0PatchConfig(
            group=group,
            buckets_per_head=cfg.buckets_per_head,
            heads_per_ngram=8,
            head_dim=128,  # 16 heads * 128 = 2048 == hidden_size
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            enable_activation_checkpointing=cfg.enable_activation_checkpointing,
            seed=cfg.seed,
        )

    bundle = patch_qwen4_for_phase0(base_model, tokenizer, patch_cfg)
    input_device = bundle.embed_tokens.weight.device

    # 3. Stratified data splits + packed train loader + fixed Gate 0 eval sets
    splits = build_stratified_splits(
        cfg.dna_dir,
        cfg.text_dir,
        max_dna_shards=cfg.max_dna_shards,
        max_text_shards=cfg.max_text_shards,
        seed=cfg.seed,
    )
    train_ds = PackedPhase0Dataset(
        dna_files=splits.dna_train_files,
        text_files=splits.text_train_files,
        tokenizer=tokenizer,
        seq_len=cfg.seq_len,
        dna_ratio=cfg.dna_ratio,
        dna_random_phase=cfg.dna_random_phase,
        dna_rc_aug_prob=cfg.dna_rc_aug_prob,
        include_dna_metadata=cfg.include_dna_metadata,
        seed=cfg.seed,
        dna_row_slice=(0.0, 0.90) if splits.single_file_dna_split else (0.0, 1.0),
        text_row_slice=(0.0, 0.90) if splits.single_file_text_split else (0.0, 1.0),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.micro_batch_size, num_workers=0)
    eval_sets = build_phase0_eval_sets(
        splits,
        tokenizer,
        seq_len=cfg.seq_len,
        num_dna_windows=cfg.eval_dna_windows,
        num_rc_pairs=cfg.eval_rc_pairs,
        num_text_windows=cfg.eval_text_windows,
        seed=cfg.seed,
    )

    # 4. Differential-LR Optimizer & Warmup+Cosine Scheduler
    total_steps = cfg.resolved_max_steps
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio)) if total_steps > 5 else 0
    param_groups = bundle.build_optimizer_param_groups(
        lr_engram=cfg.lr_engram,
        lr_embed=cfg.lr_embed,
        lr_lora=cfg.lr_lora,
        weight_decay=cfg.weight_decay,
    )
    optimizer = _create_optimizer(param_groups, cfg.optim)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_cosine_lr_lambda(warmup_steps, total_steps, cfg.min_lr_ratio),
    )

    # 5. Optional resume
    start_step = 0
    tokens_seen = 0
    step0_text_ppl: float | None = None
    if cfg.resume_from:
        meta = load_phase0_checkpoint(Path(cfg.resume_from), bundle, optimizer, scheduler)
        start_step = int(meta.get("step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        step0_text_ppl = meta.get("step0_text_ppl")

    exp_name = cfg.exp_name or f"phase0-ablation-group-{group}"
    swan_cfg = SwanLabConfig(
        project=cfg.swanlab_project,
        experiment_name=exp_name,
        description=f"Tumbleweed-X Phase 0 Bio-Engram Ablation (Group {group}, smoke={cfg.smoke_test})",
        mode=cfg.swanlab_mode,
        config={**asdict(cfg), **bundle.param_counts, "resolved_max_steps": total_steps},
    )

    all_trainable_params = [p for grp in param_groups for p in grp["params"]]
    last_eval_metrics: dict[str, float] = {}
    t_run_start = time.time()
    last_save_time = t_run_start

    with SwanLabTracker(swan_cfg) as tracker:
        # Step-0 baseline evaluation (records baseline English PPL for <2% drift check!)
        if start_step == 0:
            LOG.info("Running Step-0 Gate 0 baseline evaluation...")
            init_eval = evaluate_gate0(
                bundle,
                eval_sets,
                input_device,
                step0_text_ppl=None,
                chunk_tokens=cfg.loss_chunk_tokens,
            )
            step0_text_ppl = init_eval["eval/text_ppl"]
            last_eval_metrics = init_eval
            tracker.log(init_eval, step=0)
            if bundle.bio_engram is not None:
                tracker.log_bio_engram_stats(bundle.bio_engram, step=0)
            LOG.info(
                "Step 0 Eval | dna_ppl=%.3f | rc_gap=%.4f | text_ppl=%.3f",
                init_eval["eval/dna_ppl"],
                init_eval["eval/dna_rc_ppl_abs_gap"],
                init_eval["eval/text_ppl"],
            )

        bundle.model.train()
        data_iter = iter(train_loader)

        for step in range(start_step + 1, total_steps + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)

            accum_loss = 0.0
            accum_dna_loss = 0.0
            accum_dna_batches = 0
            accum_text_loss = 0.0
            accum_text_batches = 0
            step_tokens = 0

            for _ in range(cfg.grad_accum):
                batch = next(data_iter)
                input_ids = batch["input_ids"].to(input_device, non_blocking=True)
                labels = batch["labels"].to(input_device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(input_device, non_blocking=True)
                doc_ids = batch["doc_ids"].to(input_device, non_blocking=True)

                # Wrap BOTH forward and backward so activation checkpointing recomputation sees doc_ids!
                with bio_doc_ids_context(bundle.ple_wrapper, doc_ids):
                    out = bundle.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        labels=None,
                        use_cache=False,
                    )
                    loss, stats = compute_chunked_causal_lm_loss(
                        out.logits,
                        labels,
                        chunk_tokens=cfg.loss_chunk_tokens,
                    )
                    (loss / cfg.grad_accum).backward()

                accum_loss += stats["loss"] / cfg.grad_accum
                if not math.isnan(stats["dna_loss"]):
                    accum_dna_loss += stats["dna_loss"]
                    accum_dna_batches += 1
                if not math.isnan(stats["text_loss"]):
                    accum_text_loss += stats["text_loss"]
                    accum_text_batches += 1
                step_tokens += int(input_ids.numel())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, cfg.grad_clip).item())
            optimizer.step()
            scheduler.step()

            tokens_seen += step_tokens
            dt = max(1e-6, time.time() - t_step)
            tok_per_sec = step_tokens / dt

            if step % cfg.log_every_steps == 0 or step == 1 or step == total_steps:
                log_dict: dict[str, float | int] = {
                    "train/loss": accum_loss,
                    "train/grad_norm": grad_norm,
                    "train/tokens_seen": tokens_seen,
                    "train/tok_per_sec": tok_per_sec,
                    "train/step_time_sec": dt,
                }
                if accum_dna_batches > 0:
                    log_dict["train/dna_loss"] = accum_dna_loss / accum_dna_batches
                if accum_text_batches > 0:
                    log_dict["train/text_loss"] = accum_text_loss / accum_text_batches
                for grp in optimizer.param_groups:
                    log_dict[f"lr/{grp.get('name', 'default')}"] = float(grp["lr"])
                if torch.cuda.is_available():
                    log_dict["sys/vram_alloc_gb"] = torch.cuda.memory_allocated() / (1024**3)
                    log_dict["sys/vram_max_gb"] = torch.cuda.max_memory_allocated() / (1024**3)

                tracker.log(log_dict, step=step)
                if bundle.bio_engram is not None:
                    tracker.log_bio_engram_stats(bundle.bio_engram, step=step)

                LOG.info(
                    "Step %d/%d | loss=%.4f (dna=%.4f, text=%.4f) | gnorm=%.3f | %.0f tok/s | tokens=%.2fM",
                    step,
                    total_steps,
                    accum_loss,
                    log_dict.get("train/dna_loss", float("nan")),
                    log_dict.get("train/text_loss", float("nan")),
                    grad_norm,
                    tok_per_sec,
                    tokens_seen / 1e6,
                )

            # Periodic Gate 0 Evaluation
            if (cfg.eval_every_steps > 0 and step % cfg.eval_every_steps == 0) or step == total_steps:
                eval_metrics = evaluate_gate0(
                    bundle,
                    eval_sets,
                    input_device,
                    step0_text_ppl=step0_text_ppl,
                    chunk_tokens=cfg.loss_chunk_tokens,
                )
                last_eval_metrics = eval_metrics
                tracker.log(eval_metrics, step=step)
                LOG.info(
                    "Step %d Eval | dna_ppl=%.3f | rc_gap=%.4f | text_ppl=%.3f (drift=%+.2f%%)",
                    step,
                    eval_metrics["eval/dna_ppl"],
                    eval_metrics["eval/dna_rc_ppl_abs_gap"],
                    eval_metrics["eval/text_ppl"],
                    eval_metrics["eval/text_ppl_drift_pct"],
                )

            # Step-based OR 20-minute time-based checkpoint (Colab disconnect protection!)
            now = time.time()
            due_step = cfg.save_every_steps > 0 and step % cfg.save_every_steps == 0
            due_time = cfg.save_every_minutes > 0 and (now - last_save_time) >= cfg.save_every_minutes * 60.0
            if due_step or due_time or step == total_steps:
                ckpt_name = "final" if step == total_steps else f"step_{step:06d}"
                save_phase0_checkpoint(
                    out_dir / ckpt_name,
                    bundle,
                    optimizer,
                    scheduler,
                    state_meta={
                        "group": group,
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "step0_text_ppl": step0_text_ppl,
                        "last_eval": last_eval_metrics,
                    },
                    drive_backup_dir=cfg.drive_backup_dir,
                    hf_push_repo=cfg.hf_push_repo,
                )
                last_save_time = now

    wall_sec = time.time() - t_run_start
    summary = {
        "group": group,
        "smoke_test": cfg.smoke_test,
        "steps_completed": total_steps,
        "tokens_seen": tokens_seen,
        "wall_time_sec": round(wall_sec, 2),
        "step0_text_ppl": step0_text_ppl,
        "final_eval": last_eval_metrics,
        "param_counts": bundle.param_counts,
        "final_checkpoint": str(out_dir / "final"),
    }
    (out_dir / "phase0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    bundle.remove_hooks()
    return summary
