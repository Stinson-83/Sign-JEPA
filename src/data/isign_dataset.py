# src/data/isign_dataset.py
"""
Dataset for sign-language translation.

Reads a split CSV mapping embedding IDs to text, loads the corresponding
precomputed V-JEPA2.1 embedding tensor, and returns (embedding, text) pairs.

Optional: pass text_embed_path to a precomputed cache file produced by
scripts/precompute_text_embeddings.py.  When provided, each batch will
contain a "text_embed" key so the FrozenTextEncoder can be skipped entirely
during Stage-1 training, saving ~50ms/batch.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SignTranslationDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str,                       # "train" | "val" | "test"
        id_column: str = "embedding_id",
        text_column: str = "transcript",
        embeddings_dir: str = "embeddings",
        csv_path: str | None = None,
        max_seq_len: int | None = None,
        embedding_ext: str = ".pt",
        text_embed_path: str | None = None,  # precomputed text embeddings cache
        spatial_pool_type: str = "mean",      # "mean" → pool patches at load time; "attention" → keep [N,P,D]
    ):
        self.root = Path(root)
        # If embeddings_dir is an absolute path, pathlib will ignore self.root
        self.embeddings_dir = self.root / embeddings_dir
        self.id_column = id_column
        self.text_column = text_column
        self.max_seq_len = max_seq_len
        self.embedding_ext = embedding_ext
        self.spatial_pool_type = spatial_pool_type

        # Optional precomputed text embeddings {sample_id: tensor [D]}
        self._text_embed_cache: dict | None = None
        if text_embed_path is not None:
            cache_path = Path(text_embed_path)
            if cache_path.exists():
                self._text_embed_cache = torch.load(cache_path, map_location="cpu")
                print(f"[{split}] loaded text embed cache: {len(self._text_embed_cache)} entries")
            else:
                print(f"[{split}] WARNING: text_embed_path not found: {cache_path} — running encoder live")

        if csv_path is not None:
            resolved_csv_path = self.root / csv_path
        else:
            resolved_csv_path = self.root / f"{split}.csv"

        if not resolved_csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {resolved_csv_path}")
        self.df = pd.read_csv(resolved_csv_path)

        # validate that the expected columns exist
        for col in (id_column, text_column):
            if col not in self.df.columns:
                raise KeyError(
                    f"Column '{col}' not found in {csv_path}. "
                    f"Available columns: {self.df.columns.tolist()}"
                )

        # drop rows with missing/empty text (would corrupt the text-encoder forward)
        n_before = len(self.df)
        self.df[text_column] = self.df[text_column].astype(str).str.strip()
        self.df = self.df[self.df[text_column].ne("") & self.df[text_column].ne("nan")]
        self.df = self.df.reset_index(drop=True)
        n_dropped = n_before - len(self.df)
        if n_dropped:
            print(f"[{split}] dropped {n_dropped} rows with missing/empty text")

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, emb_id) -> Path:
        """Build the embedding path from an id, tolerating an existing extension."""
        emb_id = str(emb_id)
        if emb_id.endswith(self.embedding_ext):
            return self.embeddings_dir / emb_id
        return self.embeddings_dir / f"{emb_id}{self.embedding_ext}"

    def _load_embedding(self, path: Path) -> torch.Tensor:
        if path.suffix == ".npy":
            x = torch.from_numpy(np.load(path))
        else:
            x = torch.load(path, map_location="cpu")
        x = x.float()
        if x.dim() == 1:                  # a single clip vector → [1, D]
            x = x.unsqueeze(0)
        if x.dim() == 3:                  # [N_clips, N_patches, D]
            if self.spatial_pool_type != "attention":
                x = x.mean(dim=1)         # → [N_clips, D]  (mean pool at load time)
            # else: keep [N_clips, N_patches, D] — learnable pooler in Q-Former handles it
        if x.dim() not in (2, 3):
            raise ValueError(
                f"Expected embedding shape [N, D] or [N, P, D], got {tuple(x.shape)} for {path}"
            )
        return x

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        emb_id = row[self.id_column]
        text = str(row[self.text_column])

        path = self._resolve_path(emb_id)
        if not path.exists():
            raise FileNotFoundError(f"Embedding not found: {path}")

        s_v = self._load_embedding(path)            # [N, 1408] or [N, P, 1408]
        if self.max_seq_len is not None and s_v.size(0) > self.max_seq_len:
            s_v = s_v[: self.max_seq_len]           # truncate very long videos (temporal dim only)

        item = {
            "s_v": s_v,                              # [N, 1408] float32
            "text": text,                            # raw string for the tokenizer / text encoder
            "sample_id": str(emb_id),
        }
        if self._text_embed_cache is not None:
            sid = str(emb_id)
            if sid in self._text_embed_cache:
                item["text_embed"] = self._text_embed_cache[sid]  # [D] float32
        return item

    @classmethod
    def from_config(cls, cfg, split: str) -> "SignTranslationDataset":
        """Convenience constructor that reads from a loaded config object."""
        csv_key = f"{split}_csv"
        csv_path = getattr(cfg.data, csv_key, None)
        
        return cls(
            root=cfg.data.root,
            split=split,
            id_column=cfg.data.id_column,
            text_column=cfg.data.text_column,
            embeddings_dir=cfg.data.embeddings_dir,
            csv_path=csv_path,
            max_seq_len=getattr(cfg.data, "max_seq_len", None),
            text_embed_path=getattr(cfg.data, "text_embed_cache", None),
            spatial_pool_type=getattr(cfg.data, "spatial_pool_type", "mean"),
        )


if __name__ == "__main__":
    # quick standalone sanity check: python -m src.data.isign_dataset
    import statistics

    ds = SignTranslationDataset(root="data", split="train")
    print(f"dataset size: {len(ds)}")

    sample = ds[0]
    print(f"s_v shape: {tuple(sample['s_v'].shape)}, dtype: {sample['s_v'].dtype}")
    print(f"text: {sample['text'][:80]}")
    print(f"sample_id: {sample['sample_id']}")

    lengths = [ds[i]["s_v"].size(0) for i in range(min(200, len(ds)))]
    print(
        f"seq len (first {len(lengths)}): "
        f"min={min(lengths)}, max={max(lengths)}, mean={statistics.mean(lengths):.1f}"
    )