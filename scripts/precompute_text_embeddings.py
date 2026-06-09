# scripts/precompute_text_embeddings.py
"""
Precompute and cache frozen text embeddings for all dataset splits.

FrozenTextEncoder is completely frozen — its output for a given transcript
never changes across training steps or epochs. Running it live inside the
training loop wastes compute. This script runs it once over all splits and
saves the results to a single cache file.

Output:
    data/text_embeddings.pt
    A dict { sample_id (str) : tensor [768] } for every row across
    train + val + test splits.

NOTE: This cache is NOT currently read by the training pipeline — the
      pipeline calls FrozenTextEncoder live each step. Wiring in the cache
      is a future optimisation. Run this script now so the cache is ready.

Usage:
    python scripts/precompute_text_embeddings.py
    python scripts/precompute_text_embeddings.py --batch_size 128 --device cuda
    python scripts/precompute_text_embeddings.py --config_dir configs --output data/text_embeddings.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute frozen text embeddings")
    p.add_argument("--config_dir", type=str, default="configs")
    p.add_argument(
        "--output", type=str, default=None,
        help="Path to save the cache .pt file. "
             "Default: <data.root>/text_embeddings.pt"
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument(
        "--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--splits", type=str, nargs="+", default=["train", "val", "test"],
        help="Which splits to process"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    from src.utils.config import load_config
    from src.models.text_encoder import FrozenTextEncoder

    cfg_dir = Path(args.config_dir)
    cfg = load_config(cfg_dir / "data.yaml", cfg_dir / "model.yaml")

    output_path = Path(args.output) if args.output else \
        Path(cfg.data.root) / "text_embeddings.pt"

    # ── Load text encoder ─────────────────────────────────────────────────
    print(f"Loading FrozenTextEncoder ({cfg.model.text_encoder_name})...")
    encoder = FrozenTextEncoder(cfg).to(device)
    encoder.eval()

    # ── Collect all (sample_id, transcript) rows across splits ───────────
    rows: list[tuple[str, str]] = []
    for split in args.splits:
        explicit = getattr(cfg.data, f"{split}_csv", None)
        if explicit:
            p = Path(explicit)
            csv_path = p if p.is_absolute() else Path(cfg.data.root) / p
        else:
            csv_path = Path(cfg.data.root) / f"{split}.csv"
        if not csv_path.exists():
            print(f"  WARNING: {csv_path} not found — skipping")
            continue
        df = pd.read_csv(csv_path)
        id_col   = cfg.data.id_column
        text_col = cfg.data.text_column

        # drop empty transcripts (same guard as the dataset class)
        df[text_col] = df[text_col].astype(str).str.strip()
        df = df[df[text_col].ne("") & df[text_col].ne("nan")]

        split_rows = list(zip(df[id_col].astype(str), df[text_col]))
        rows.extend(split_rows)
        print(f"  {split}: {len(split_rows)} samples")

    if not rows:
        raise RuntimeError("No rows collected — check CSV paths and column names.")

    # Deduplicate by sample_id (same video may appear in multiple splits if
    # the dataset has overlapping IDs — unlikely but safe to handle)
    seen: set[str] = set()
    unique_rows = []
    for sid, text in rows:
        if sid not in seen:
            unique_rows.append((sid, text))
            seen.add(sid)
    print(f"\nTotal unique samples: {len(unique_rows)}")

    # ── Encode in batches ─────────────────────────────────────────────────
    cache: dict[str, torch.Tensor] = {}
    B = args.batch_size
    n_batches = (len(unique_rows) + B - 1) // B
    t0 = time.time()

    for i in range(n_batches):
        batch_rows = unique_rows[i * B : (i + 1) * B]
        sample_ids = [r[0] for r in batch_rows]
        texts      = [r[1] for r in batch_rows]

        with torch.no_grad():
            embeds = encoder(texts)["target_embedding"]  # [b, 768]

        # Move to CPU before storing — cache lives in RAM, not on GPU
        embeds_cpu = embeds.cpu()
        for sid, emb in zip(sample_ids, embeds_cpu):
            cache[sid] = emb  # [768]

        if (i + 1) % max(1, n_batches // 10) == 0 or (i + 1) == n_batches:
            pct = 100 * (i + 1) / n_batches
            elapsed = time.time() - t0
            print(f"  [{pct:5.1f}%]  batch {i+1}/{n_batches}  "
                  f"({len(cache)} embeddings)  {elapsed:.1f}s")

    # ── Validate ──────────────────────────────────────────────────────────
    assert len(cache) == len(unique_rows), (
        f"Cache size {len(cache)} != unique rows {len(unique_rows)}"
    )
    sample_emb = next(iter(cache.values()))
    expected_dim = cfg.model.text_embed_dim
    assert sample_emb.shape == (expected_dim,), (
        f"Expected embedding shape ({expected_dim},), got {sample_emb.shape}"
    )
    assert not any(torch.isnan(e).any() for e in cache.values()), \
        "NaN detected in cached embeddings"

    # ── Save ──────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)

    size_mb = output_path.stat().st_size / 1e6
    total_time = time.time() - t0
    print(f"\nSaved {len(cache)} embeddings → {output_path}  ({size_mb:.1f} MB)")
    print(f"Total time: {total_time:.1f}s")
    print(f"\nEach embedding: {sample_emb.shape}, dtype={sample_emb.dtype}")
    print("Done.")


if __name__ == "__main__":
    main()
