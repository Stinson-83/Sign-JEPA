# scripts/eval_translation.py
"""
Evaluate a trained Stage-2 model on the test split.

Runs beam-search decoding over the full test set and reports BLEU-1..4 and
chrF.  Predictions are written to outputs/predictions/<run_name>.txt so they
can be inspected or re-scored with other tools.

Usage:
    python scripts/eval_translation.py --checkpoint checkpoints/stage2/best.pt
    python scripts/eval_translation.py --checkpoint checkpoints/stage2/best.pt --split val
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_fn
from src.data.isign_dataset import SignTranslationDataset
from src.evaluation.beam_search import beam_search_decode
from src.evaluation.translation_eval import compute_bleu
from src.models.pipeline import SignLanguageStage2Pipeline
from src.utils.config import load_config
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Stage-2 translation model")
    p.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to Stage-2 checkpoint (.pt)"
    )
    p.add_argument(
        "--split", type=str, default="test", choices=["train", "val", "test"],
        help="Dataset split to evaluate on"
    )
    p.add_argument(
        "--config_dir", type=str, default="configs",
    )
    p.add_argument(
        "--output_dir", type=str, default="outputs/predictions",
        help="Directory to write hypothesis and reference files"
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--beam_width", type=int, default=None,
                   help="Override beam width from config (e.g. 4)")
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

    # ── Dataset ──────────────────────────────────────────────────────────
    ds = SignTranslationDataset.from_config(cfg, args.split)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=getattr(cfg.data, "num_workers", 4),
        collate_fn=collate_fn,
    )

    # ── Pipeline ─────────────────────────────────────────────────────────
    pipeline = SignLanguageStage2Pipeline(cfg)
    ckpt_path = args.checkpoint
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    epoch = pipeline.load_checkpoint(ckpt_path)
    pipeline = pipeline.to(device)
    pipeline.eval()
    print(f"Loaded checkpoint '{ckpt_path}' (epoch {epoch})")
    print(f"Evaluating on '{args.split}' split ({len(ds)} samples)…")

    # ── Decoding ─────────────────────────────────────────────────────────
    if args.beam_width is not None:
        cfg.stage2.generation.beam_width = args.beam_width

    all_hypotheses: list[str] = []
    all_references: list[str] = []
    all_ids: list[str] = []

    for batch in loader:
        preds = beam_search_decode(pipeline, batch, cfg, device)
        all_hypotheses.extend(preds)
        all_references.extend(batch["text"])
        all_ids.extend(batch["sample_id"])

    assert len(all_hypotheses) == len(all_references) == len(ds), (
        "Decoded sample count does not match dataset size — check for dropped batches"
    )

    # ── Metrics ──────────────────────────────────────────────────────────
    metrics = compute_bleu(all_hypotheses, all_references)
    print("\n── Evaluation results ──")
    for k, v in metrics.items():
        print(f"  {k:8s}: {v:.2f}")

    # ── Save predictions ──────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_stem = Path(ckpt_path).stem
    hyp_file = out_dir / f"{ckpt_stem}_{args.split}_hypotheses.txt"
    ref_file = out_dir / f"{ckpt_stem}_{args.split}_references.txt"
    id_file = out_dir / f"{ckpt_stem}_{args.split}_ids.txt"

    hyp_file.write_text("\n".join(all_hypotheses), encoding="utf-8")
    ref_file.write_text("\n".join(all_references), encoding="utf-8")
    id_file.write_text("\n".join(all_ids), encoding="utf-8")

    print(f"\nPredictions saved to: {hyp_file}")
    print(f"References   saved to: {ref_file}")


if __name__ == "__main__":
    main()
