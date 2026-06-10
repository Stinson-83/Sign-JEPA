# src/data/collate.py
"""
Collate function for batching variable-length sign-video embeddings.

Each dataset item is a dict:
    {"s_v": [N_i, D] or [N_i, P, D], "text": str, "sample_id": str}

When spatial_pool_type == "mean" (default), s_v is 2D [N_i, 1408] (patches
already pooled at load time). When spatial_pool_type == "attention", s_v is
3D [N_i, P, 1408] and the patch dim is kept for the learnable SpatialAttentionPooler
inside the Q-Former. pad_sequence handles both shapes since it pads along dim=0
(the temporal dim N_i) regardless of trailing dimensions.

Mask is always [B, N_max] — temporal only; patch positions are always valid.
"""

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch: list[dict]) -> dict:
    s_v_list = [item["s_v"] for item in batch]              # list of [N_i, 1408]
    lengths = torch.tensor([s.size(0) for s in s_v_list])   # [B]

    # pad to the longest sequence in THIS batch  ->  [B, N_max, 1408]
    # pad_sequence fills the tail with zeros; the mask tells the model to ignore it
    s_v_padded = pad_sequence(s_v_list, batch_first=True)

    # attention mask: True where a clip is real, False where it's padding -> [B, N_max]
    max_len = s_v_padded.size(1)
    mask = torch.arange(max_len)[None, :] < lengths[:, None]

    out = {
        "s_v": s_v_padded,                                  # [B, N_max, 1408] float32
        "mask": mask,                                       # [B, N_max] bool, True = real
        "lengths": lengths,                                 # [B] original lengths (debug/logging)
        "text": [item["text"] for item in batch],           # list[str], length B
        "sample_id": [item["sample_id"] for item in batch], # list[str], length B
    }

    # Stack precomputed text embeddings when available (Stage 1 JEPA targets)
    if "text_embed" in batch[0]:
        out["text_embed"] = torch.stack([item["text_embed"] for item in batch])  # [B, D]

    return out


if __name__ == "__main__":
    # standalone test with fake data: python -m src.data.collate
    fake_batch = [
        {"s_v": torch.randn(47, 1408), "text": "first sentence", "sample_id": "vid_001"},
        {"s_v": torch.randn(33, 1408), "text": "second one",     "sample_id": "vid_002"},
        {"s_v": torch.randn(62, 1408), "text": "a third",        "sample_id": "vid_003"},
        {"s_v": torch.randn(29, 1408), "text": "and fourth",     "sample_id": "vid_004"},
    ]
    out = collate_fn(fake_batch)
    print("s_v:    ", tuple(out["s_v"].shape))     # (4, 62, 1408)
    print("mask:   ", tuple(out["mask"].shape), out["mask"].dtype)   # (4, 62) torch.bool
    print("lengths:", out["lengths"].tolist())     # [47, 33, 62, 29]
    print("text:   ", out["text"])

    # correctness checks
    assert out["mask"][1].sum().item() == 33, "mask should mark 33 real clips in row 1"
    assert torch.count_nonzero(out["s_v"][1, 33:]) == 0, "padding region should be zeros"
    print("checks passed")