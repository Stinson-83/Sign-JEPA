# scripts/train_stage2.py
"""
Entry point for Stage-2 training (Q-Former + Projection → mT5 generation).

Loads Stage-1 Q-Former weights from the path specified in stage2.yaml
(stage2.stage1_checkpoint), then trains for generation.

Usage:
    python scripts/train_stage2.py [--seed 42] [--device cuda]
    python scripts/train_stage2.py --bleu_eval_batches 10
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_fn
from src.data.isign_dataset import SignTranslationDataset
from src.models.pipeline import SignLanguageStage2Pipeline
from src.training.stage2_trainer import Stage2Trainer
from src.utils.config import load_config
from src.utils.logging import Logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--config_dir", type=str, default="configs",
        help="Directory that contains data.yaml / model.yaml / stage1.yaml / stage2.yaml"
    )
    p.add_argument(
        "--bleu_eval_batches", type=int, default=0,
        help="Number of val batches to run beam search on during eval (0 = skip BLEU)"
    )
    p.add_argument(
        "--resume", type=str, default=None,
        help="Path to a Stage-2 checkpoint to resume from"
    )
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    cfg_dir = Path(args.config_dir)

    cfg = load_config(
        cfg_dir / "data.yaml",
        cfg_dir / "model.yaml",
        cfg_dir / "stage1.yaml",
        cfg_dir / "stage2.yaml",
    )

    # ── Datasets & loaders ───────────────────────────────────────────────
    train_ds = SignTranslationDataset.from_config(cfg, "train")
    val_ds = SignTranslationDataset.from_config(cfg, "val")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=getattr(cfg.data, "pin_memory", True),
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=getattr(cfg.data, "pin_memory", True),
        collate_fn=collate_fn,
    )

    # ── Pipeline ─────────────────────────────────────────────────────────
    pipeline = SignLanguageStage2Pipeline(cfg)

    # Resume from Stage-2 checkpoint if provided (overrides Stage-1 init)
    if args.resume:
        epoch = pipeline.load_checkpoint(args.resume)
        print(f"Resumed Stage-2 from '{args.resume}' (epoch {epoch})")

    n_trainable = sum(p.numel() for p in pipeline.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in pipeline.parameters())

    # ── Logger ───────────────────────────────────────────────────────────
    logger = Logger(cfg.stage2)
    logger.info(f"Trainable params: {n_trainable:,} / {n_total:,}")
    logger.info(f"Train batches: {len(train_loader)},  Val batches: {len(val_loader)}")

    # ── Trainer ──────────────────────────────────────────────────────────
    trainer = Stage2Trainer(
        cfg=cfg,
        pipeline=pipeline,
        train_loader=train_loader,
        val_loader=val_loader,
        logger=logger,
        device=device,
        bleu_eval_batches=args.bleu_eval_batches,
        resumed=args.resume is not None,
    )
    trainer.train()
    logger.finish()


if __name__ == "__main__":
    main()
