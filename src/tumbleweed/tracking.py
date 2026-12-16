"""
SwanLab Experiment Tracking Integration for Tumbleweed-X.

All training scripts (Phase 0 Bio-Engram ablation, Phase 2 cross-modal alignment,
Phase 3 BioReason SFT, Phase 4 Async-GRPO) log metrics, hyperparams, Bio-Engram gate
norms, and per-modality projector statistics through `SwanLabTracker`.

Credentials hygiene:
- NEVER hardcode API keys in source files.
- Authenticate once via `swanlab login` (`~/.swanlab/`) or set `SWANLAB_API_KEY` in the
  runtime environment (e.g. Modal Secret / Colab Secret / untracked `.env`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

LOG = logging.getLogger("tumbleweed.tracking")


@dataclass
class SwanLabConfig:
    project: str = "tumbleweed-x"
    experiment_name: str | None = None
    description: str | None = None
    mode: str = "cloud"  # "cloud" | "local" | "disabled"
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)


class SwanLabTracker:
    """Thin, fault-tolerant context-manager wrapper around SwanLab."""

    def __init__(self, cfg: SwanLabConfig) -> None:
        self.cfg = cfg
        self._run: Any = None
        self._swanlab: Any = None

    def start(self) -> "SwanLabTracker":
        if self.cfg.mode == "disabled":
            LOG.info("SwanLab tracker disabled (mode='disabled').")
            return self

        import swanlab

        self._swanlab = swanlab
        api_key = os.environ.get("SWANLAB_API_KEY")
        if api_key and self.cfg.mode == "cloud":
            swanlab.login(api_key=api_key, save=False)

        self._run = swanlab.init(
            project=self.cfg.project,
            experiment_name=self.cfg.experiment_name,
            description=self.cfg.description,
            config=self.cfg.config,
            mode=self.cfg.mode,
        )
        LOG.info(
            "SwanLab run started: project=%s, experiment=%s, mode=%s",
            self.cfg.project,
            self.cfg.experiment_name,
            self.cfg.mode,
        )
        return self

    def log(self, metrics: dict[str, float | int], step: int | None = None) -> None:
        if self._swanlab is None or self.cfg.mode == "disabled":
            return
        if step is not None:
            self._swanlab.log(metrics, step=step)
        else:
            self._swanlab.log(metrics)

    def log_bio_engram_stats(self, bio_engram: Any, step: int) -> None:
        """Log Layer-2 Bio-Engram residual gate values & table weight norm for ablation tracking."""
        import torch

        with torch.no_grad():
            gates = bio_engram.res_gate.detach().float().cpu().tolist()
            metrics: dict[str, float] = {
                "bio_engram/gate_abs_mean": sum(abs(g) for g in gates) / max(1, len(gates)),
                "bio_engram/table_rms": float(bio_engram.table.weight.detach().float().pow(2).mean().sqrt().item()),
            }
            for i, g in enumerate(gates):
                metrics[f"bio_engram/gate_branch_{i}"] = float(g)
        self.log(metrics, step=step)

    def log_projector_stats(self, projectors: Any, step: int) -> None:
        """Log per-modality Projector output scales to catch modality imbalance early."""
        metrics = {
            "projector/dna_scale": float(projectors.dna_proj.out_scale.detach().item()),
            "projector/aa_scale": float(projectors.aa_proj.out_scale.detach().item()),
            "projector/mol_scale": float(projectors.mol_proj.out_scale.detach().item()),
        }
        self.log(metrics, step=step)

    def finish(self) -> None:
        if self._swanlab is not None and self.cfg.mode != "disabled":
            self._swanlab.finish()
        self._run = None

    def __enter__(self) -> "SwanLabTracker":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.finish()
