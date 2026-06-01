# src/training/stage2_trainer.py
"""
Stage-2 trainer: Q-Former + Projection → frozen/LoRA mT5 generation training.

Key differences from Stage 1:
  - Loads Q-Former weights from a Stage-1 checkpoint before training starts.
  - Two separate learning-rate groups: qformer_lr (smaller) and projection_lr.
  - Validation reports both LM loss and BLEU-4 on a small val subset.
  - Optional JEPA auxiliary loss is handled inside the pipeline forward.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.utils.logging import Logger


class Stage2Trainer:
    """
    Owns the training loop for Stage 2.

    Args:
        cfg:           merged config namespace (data + model + stage1 + stage2)
        pipeline:      SignLanguageStage2Pipeline instance
        train_loader:  DataLoader for the training split
        val_loader:    DataLoader for the validation split
        logger:        Logger instance
        device:        torch.device to train on
        bleu_eval_batches: how many val batches to run through beam search for BLEU
                           (0 = skip BLEU during training)
    """

    def __init__(
        self,
        cfg,
        pipeline: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        logger: Logger,
        device: torch.device,
        bleu_eval_batches: int = 0,
        resumed: bool = False,
    ):
        self.cfg = cfg
        self.s2 = cfg.stage2
        self.pipeline = pipeline.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger
        self.device = device
        self.bleu_eval_batches = bleu_eval_batches

        # Load Stage-1 Q-Former weights — skipped when resuming a Stage-2 checkpoint
        # to avoid overwriting the already-trained Stage-2 Q-Former.
        if not resumed:
            s1_ckpt = getattr(self.s2, "stage1_checkpoint", None)
            if s1_ckpt:
                resumed_epoch = self.pipeline.load_stage1_checkpoint(s1_ckpt)
                self.logger.info(
                    f"Loaded Stage-1 checkpoint '{s1_ckpt}' (epoch {resumed_epoch})"
                )

        self.optimizer = self._build_optimizer()
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.s2.schedule.warmup_steps,
            num_training_steps=self.s2.schedule.total_steps,
        )
        self.dtype, self.scaler = self._build_precision()

        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_val_bleu4 = -1.0

    # ------------------------------------------------------------------ #
    #  Setup helpers                                                       #
    # ------------------------------------------------------------------ #

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        Three learning-rate groups:
          - Q-Former params   → qformer_lr   (small, already trained in Stage 1)
          - Projection params → projection_lr (freshly initialised linear+norm)
          - LoRA adapter params → lora_lr    (standard LoRA LR, ~10× higher than others)

        LoRA adapters (lora_A / lora_B) start at/near zero and need a high LR to
        warm up quickly. At projection_lr=1e-5 they barely move, leaving the frozen
        decoder unable to handle visual tokens for many epochs.
        """
        opt_cfg = self.s2.optimizer
        qformer_lr   = getattr(self.s2, "qformer_lr",   1e-5)
        projection_lr = getattr(self.s2, "projection_lr", 1e-5)
        lora_lr       = getattr(self.s2, "lora_lr",       1e-4)

        qformer_params = list(self.pipeline.qformer.parameters())
        qformer_ids    = {id(p) for p in qformer_params}

        lora_params  = []
        other_params = []
        for name, p in self.pipeline.named_parameters():
            if not p.requires_grad or id(p) in qformer_ids:
                continue
            if "lora_" in name:
                lora_params.append(p)
            else:
                other_params.append(p)

        param_groups = [
            {"params": [p for p in qformer_params if p.requires_grad], "lr": qformer_lr},
            {"params": other_params,  "lr": projection_lr},
            {"params": lora_params,   "lr": lora_lr},
        ]
        return torch.optim.AdamW(
            param_groups,
            weight_decay=opt_cfg.weight_decay,
            betas=tuple(opt_cfg.betas),
        )

    def _build_precision(self):
        mp = getattr(self.s2, "mixed_precision", "no")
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
            f"Stage 2 training — {self.s2.epochs} epochs, "
            f"device={self.device}, precision={getattr(self.s2, 'mixed_precision', 'no')}"
        )
        for epoch in range(self.s2.epochs):
            self.logger.info(f"── Epoch {epoch + 1}/{self.s2.epochs} ──")
            self._train_epoch(epoch)

        save_dir = Path(self.s2.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline.save_checkpoint(
            str(save_dir / "final.pt"), epoch=self.s2.epochs - 1
        )
        self.logger.info("Stage 2 training complete.")

    # ------------------------------------------------------------------ #
    #  Epoch loop                                                          #
    # ------------------------------------------------------------------ #

    def _train_epoch(self, epoch: int):
        self.pipeline.train()
        self.optimizer.zero_grad()

        accum = getattr(self.s2, "grad_accum_steps", 1)
        clip_norm = getattr(self.s2, "grad_clip_norm", 1.0)
        save_dir = Path(self.s2.save_dir)

        for local_step, batch in enumerate(self.train_loader):
            batch = self._to_device(batch)

            with self._autocast():
                total_loss, log_dict = self.pipeline(batch)

            if torch.isnan(total_loss):
                raise RuntimeError(
                    f"NaN loss at epoch={epoch} local_step={local_step}."
                )

            scaled = total_loss / accum
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if (local_step + 1) % accum != 0:
                continue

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
            if self.global_step % self.s2.log_every == 0:
                lrs = self.scheduler.get_last_lr()
                log_dict["lr_qformer"]    = lrs[0]
                log_dict["lr_projection"] = lrs[1] if len(lrs) > 1 else lrs[0]
                log_dict["lr_lora"]       = lrs[2] if len(lrs) > 2 else lrs[0]
                self.logger.log(log_dict, step=self.global_step)

            # ── eval & checkpoint ────────────────────────────────────────
            if self.global_step % self.s2.eval_every == 0:
                val_metrics = self._evaluate()
                self.logger.log(val_metrics, step=self.global_step)

                save_dir.mkdir(parents=True, exist_ok=True)
                self.pipeline.save_checkpoint(
                    str(save_dir / "last.pt"),
                    epoch=epoch,
                    optimizer=self.optimizer,
                )
                val_loss = val_metrics["val/loss_lm"]
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.pipeline.save_checkpoint(
                        str(save_dir / "best_loss.pt"), epoch=epoch
                    )
                    self.logger.info(
                        f"  ↳ new best val LM loss: {val_loss:.4f} (step {self.global_step})"
                    )

                # Track best BLEU-4 separately — val loss and BLEU can diverge
                val_bleu4 = val_metrics.get("val/bleu4", -1.0)
                if val_bleu4 > self.best_val_bleu4:
                    self.best_val_bleu4 = val_bleu4
                    self.pipeline.save_checkpoint(
                        str(save_dir / "best.pt"), epoch=epoch
                    )
                    self.logger.info(
                        f"  ↳ new best val BLEU-4: {val_bleu4:.4f} (step {self.global_step})"
                    )

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _evaluate(self) -> dict:
        self.pipeline.eval()
        total_lm, n = 0.0, 0

        hypotheses, references = [], []

        for i, batch in enumerate(self.val_loader):
            batch = self._to_device(batch)
            with self._autocast():
                _, log_dict = self.pipeline(batch)
            total_lm += log_dict["loss_lm"]
            n += 1

            # BLEU decoding on a capped number of batches
            if self.bleu_eval_batches > 0 and i < self.bleu_eval_batches:
                preds = self._decode_batch(batch)
                hypotheses.extend(preds)
                references.extend(batch["text"])

        metrics = {"val/loss_lm": total_lm / max(n, 1)}

        if hypotheses:
            from src.evaluation.translation_eval import compute_bleu
            bleu = compute_bleu(hypotheses, references)
            metrics.update({f"val/{k}": v for k, v in bleu.items()})

        self.pipeline.train()
        return metrics

    @torch.no_grad()
    def _decode_batch(self, batch: dict) -> list[str]:
        """Run greedy/beam decode for a single batch (used during val BLEU)."""
        from src.evaluation.beam_search import beam_search_decode
        return beam_search_decode(self.pipeline, batch, self.cfg, self.device)

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    def _to_device(self, batch: dict) -> dict:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
