# scripts/precompute_spatial_pooling.py
"""
Reduces raw V-JEPA2.1 patch-token embeddings to clip-level embeddings.

Raw V-JEPA output shape:  [N_clips, N_patches, D]   (e.g. [35, 196, 1408])
Pipeline expected shape:  [N_clips, D]               (e.g. [35, 1408])

This script walks every .pt / .npy file in the input directory, applies
SpatialPooler, and saves the result to the output directory.  Input and output
can be the same directory (files are overwritten only after a successful pool).

Usage:
    # pool in-place (overwrites raw files — make a backup first)
    python scripts/precompute_spatial_pooling.py \\
        --input_dir  data/embeddings_raw \\
        --output_dir data/embeddings

    # dry-run: print shapes without writing anything
    python scripts/precompute_spatial_pooling.py \\
        --input_dir data/embeddings_raw --dry_run

    # use config file for pool_type and embedding_dim
    python scripts/precompute_spatial_pooling.py \\
        --input_dir data/embeddings_raw --output_dir data/embeddings \\
        --config_dir configs
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.data.spatial_pooling import SpatialPooler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Spatial pooling for V-JEPA embeddings")
    p.add_argument(
        "--input_dir", type=str, required=True,
        help="Directory containing raw [N, P, D] .pt or .npy embedding files"
    )
    p.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to write pooled [N, D] files. Defaults to input_dir (in-place)."
    )
    p.add_argument(
        "--pool_type", type=str, default="mean",
        choices=SpatialPooler.SUPPORTED,
        help="Spatial pooling strategy"
    )
    p.add_argument(
        "--embedding_dim", type=int, default=1408,
        help="Expected embedding dim D (used for validation)"
    )
    p.add_argument(
        "--config_dir", type=str, default=None,
        help="If provided, reads pool_type and embedding_dim from configs/"
    )
    p.add_argument(
        "--dry_run", action="store_true",
        help="Print shapes for the first 5 files without writing anything"
    )
    p.add_argument(
        "--ext", type=str, default=".pt",
        choices=[".pt", ".npy"],
        help="File extension of the embedding files"
    )
    return p.parse_args()


def load_embedding(path: Path) -> torch.Tensor:
    """Load a .pt or .npy file and return a float32 tensor."""
    if path.suffix == ".npy":
        x = torch.from_numpy(np.load(path))
    else:
        x = torch.load(path, map_location="cpu", weights_only=True)
    return x.float()


def save_embedding(x: torch.Tensor, path: Path) -> None:
    """Save a tensor to .pt or .npy, matching the file extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(str(path), x.numpy())
    else:
        torch.save(x, path)


def main() -> None:
    args = parse_args()

    # ── Config override ───────────────────────────────────────────────────
    pool_type = args.pool_type
    embedding_dim = args.embedding_dim

    if args.config_dir:
        from src.utils.config import load_config
        cfg = load_config(Path(args.config_dir) / "data.yaml")
        pool_type = getattr(cfg.data, "spatial_pool_type", pool_type)
        embedding_dim = getattr(cfg.data, "embedding_dim", embedding_dim)
        print(f"Config override: pool_type={pool_type}, embedding_dim={embedding_dim}")

    # ── Paths ─────────────────────────────────────────────────────────────
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(input_dir.glob(f"*{args.ext}"))
    if not files:
        raise FileNotFoundError(
            f"No {args.ext} files found in {input_dir}"
        )

    print(f"Found {len(files)} {args.ext} files in {input_dir}")
    print(f"Pool type : {pool_type}")
    print(f"Output dir: {output_dir}")
    if args.dry_run:
        print("DRY RUN — no files will be written\n")

    # ── Pooler ────────────────────────────────────────────────────────────
    pooler = SpatialPooler(pool_type=pool_type, embedding_dim=embedding_dim)

    # ── Process ───────────────────────────────────────────────────────────
    n_ok = 0
    n_skipped = 0
    n_err = 0
    t0 = time.time()

    for i, fpath in enumerate(files):
        try:
            x = load_embedding(fpath)

            # Already pooled — skip silently
            if x.dim() == 2:
                n_skipped += 1
                if args.dry_run and i < 5:
                    print(f"  SKIP  {fpath.name}  shape={tuple(x.shape)}  (already 2D)")
                continue

            if x.dim() != 3:
                raise ValueError(
                    f"Expected 3D [N, P, D], got {x.dim()}D shape {tuple(x.shape)}"
                )

            pooled = pooler(x)   # [N, P, D] → [N, D]

            if args.dry_run:
                if i < 5:
                    print(
                        f"  POOL  {fpath.name}  "
                        f"{tuple(x.shape)} → {tuple(pooled.shape)}"
                    )
                if i == 5:
                    print(f"  ... (showing first 5 only)")
            else:
                out_path = output_dir / fpath.name
                save_embedding(pooled, out_path)

            n_ok += 1

        except Exception as exc:
            print(f"  ERROR {fpath.name}: {exc}")
            n_err += 1

    elapsed = time.time() - t0

    print(f"\n{'DRY RUN ' if args.dry_run else ''}Summary:")
    print(f"  Pooled  : {n_ok}")
    print(f"  Skipped : {n_skipped}  (already 2D)")
    print(f"  Errors  : {n_err}")
    print(f"  Time    : {elapsed:.1f}s")

    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
