# src/training/stage1_trainer.py
"""
Stage-1 trainer: Q-Former + Predictor + VTM/VTG heads alignment training.

Handles:
  - AdamW optimisation over all trainable parameters
  - Cosine-with-warmup LR schedule
  - Mixed precision (bf16 / fp16 / none)
  - Gradient accumulation and gradient clipping
  - Per-step logging (console + wandb)
  - Periodic validation and best-checkpoint saving
  - NaN detection to catch silent loss explosions early
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.utils.logging import Logger


class Stage1Trainer:
    """
    Owns the training loop for Stage 1.

    Args:
        cfg:          merged config namespace (data + model + stage1)
        pipeline:     SignLanguageStage1Pipeline (or .from_pretrained variant)
        train_loader: DataLoader for the training split
        val_loader:   DataLoader for the validation split
        logger:       Logger instance (console + optional wandb)
        device:       torch.device to train on
    """

    def __init__(
        self,
        cfg,
        pipeline: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        logger: Logger,
        device: torch.device,
    ):
        self.cfg = cfg
        self.s1 = cfg.stage1
        self.pipeline = pipeline.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger
        self.device = device

        self.optimizer = self._build_optimizer()
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.s1.schedule.warmup_steps,
            num_training_steps=self.s1.schedule.total_steps,
        )
        self.dtype, self.scaler = self._build_precision()

        self.global_step = 0
        self.best_val_loss = float("inf")

    # ------------------------------------------------------------------ #
    #  Setup helpers                                                       #
    # ------------------------------------------------------------------ #

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_cfg = self.s1.optimizer
        trainable = [p for p in self.pipeline.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            trainable,
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.weight_decay,
            betas=tuple(opt_cfg.betas),
        )

    def _build_precision(self):
        """Returns (autocast dtype or None, GradScaler or None)."""
        mp = getattr(self.s1, "mixed_precision", "no")
        if mp == "bf16":
            return torch.bfloat16, None
        if mp == "fp16":
            return torch.float16, torch.cuda.amp.GradScaler()
        return None, None

    def _autocast(self):
        if self.dtype is not None:
            return torch.autocast(device_type=self.device.type, dtype=self.dtype)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def train(self):
        self.logger.info(
            f"Stage 1 training — {self.s1.epochs} epochs, "
            f"device={self.device}, precision={getattr(self.s1, 'mixed_precision', 'no')}"
        )
        for epoch in range(self.s1.epochs):
            self.logger.info(f"── Epoch {epoch + 1}/{self.s1.epochs} ──")
            self._train_epoch(epoch)

        # Final checkpoint
        save_dir = Path(self.s1.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline.save_checkpoint(
            str(save_dir / "final.pt"), epoch=self.s1.epochs - 1
        )
        self.logger.info("Stage 1 training complete.")

    # ------------------------------------------------------------------ #
    #  Epoch loop                                                          #
    # ------------------------------------------------------------------ #

    def _train_epoch(self, epoch: int):
        self.pipeline.train()
        self.optimizer.zero_grad()

        accum = getattr(self.s1, "grad_accum_steps", 1)
        clip_norm = getattr(self.s1, "grad_clip_norm", 1.0)
        save_dir = Path(self.s1.save_dir)

        for local_step, batch in enumerate(self.train_loader):
            batch = self._to_device(batch)

            with self._autocast():
                total_loss, log_dict = self.pipeline(batch, epoch=epoch)

            # NaN guard — silent NaNs break everything downstream
            if torch.isnan(total_loss):
                raise RuntimeError(
                    f"NaN loss at epoch={epoch} local_step={local_step}. "
                    "Check learning rate, input normalisation, and loss weights."
                )

            scaled = total_loss / accum
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if (local_step + 1) % accum != 0:
                continue

            # ── optimiser step ──────────────────────────────────────────
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.pipeline.parameters() if p.requires_grad],
                clip_norm,
            )

            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()
            self.global_step += 1

            # ── logging ─────────────────────────────────────────────────
            if self.global_step % self.s1.log_every == 0:
                log_dict["lr"] = self.scheduler.get_last_lr()[0]
                self.logger.log(log_dict, step=self.global_step)

            # ── eval & checkpoint ────────────────────────────────────────
            if self.global_step % self.s1.eval_every == 0:
                val_loss = self._evaluate()
                self.logger.log({"val/loss_total": val_loss}, step=self.global_step)

                save_dir.mkdir(parents=True, exist_ok=True)
                self.pipeline.save_checkpoint(
                    str(save_dir / "last.pt"),
                    epoch=epoch,
                    optimizer=self.optimizer,
                )
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.pipeline.save_checkpoint(
                        str(save_dir / "best.pt"), epoch=epoch
                    )
                    self.logger.info(
                        f"  ↳ new best val loss: {val_loss:.4f} (step {self.global_step})"
                    )

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _evaluate(self) -> float:
        self.pipeline.eval()
        total, n = 0.0, 0
        for batch in self.val_loader:
            batch = self._to_device(batch)
            with self._autocast():
                loss, _ = self.pipeline(batch, epoch=0)
            total += loss.item()
            n += 1
        self.pipeline.train()
        return total / max(n, 1)

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    def _to_device(self, batch: dict) -> dict:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
