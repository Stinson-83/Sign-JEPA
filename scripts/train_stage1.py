# scripts/train_stage1.py
"""
Entry point for Stage-1 training (Q-Former alignment: VTC + VTM + VTG + JEPA).

Usage:
    python scripts/train_stage1.py [--pretrained] [--seed 42] [--device cuda]
"""
import argparse
import sys
from pathlib import Path

# Add project root to sys.path so `src.*` imports resolve when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_fn
from src.data.isign_dataset import SignTranslationDataset
from src.models.pipeline import SignLanguageStage1Pipeline
from src.training.stage1_trainer import Stage1Trainer
from src.utils.config import load_config
from src.utils.logging import Logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 training")
    p.add_argument(
        "--pretrained", action="store_true",
        help="Initialise Q-Former from BLIP-2 pretrained weights (~5 GB download)"
    )
    p.add_argument(
        "--bert_init", action="store_true",
        help="Initialise QFormer self-attention layers from bert-base-uncased (~440 MB). "
             "Better than random init, much cheaper than full BLIP-2."
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--config_dir", type=str, default="configs",
        help="Directory that contains data.yaml / model.yaml / stage1.yaml"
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
    if args.pretrained:
        pipeline = SignLanguageStage1Pipeline.from_pretrained(cfg)
    elif args.bert_init:
        from src.models.qformer import SignLanguageVideoQFormer
        pipeline = SignLanguageStage1Pipeline(cfg)
        pipeline.qformer = SignLanguageVideoQFormer.from_bert_weights(cfg)
    else:
        pipeline = SignLanguageStage1Pipeline(cfg)

    n_trainable = sum(p.numel() for p in pipeline.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in pipeline.parameters())

    # ── Logger ───────────────────────────────────────────────────────────
    logger = Logger(cfg.stage1)
    logger.info(f"Trainable params: {n_trainable:,} / {n_total:,}")
    logger.info(f"Train batches: {len(train_loader)},  Val batches: {len(val_loader)}")

    # ── Trainer ──────────────────────────────────────────────────────────
    trainer = Stage1Trainer(
        cfg=cfg,
        pipeline=pipeline,
        train_loader=train_loader,
        val_loader=val_loader,
        logger=logger,
        device=device,
    )
    trainer.train()
    logger.finish()


if __name__ == "__main__":
    main()
