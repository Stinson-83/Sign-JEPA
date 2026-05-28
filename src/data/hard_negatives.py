# src/data/hard_negatives.py
"""
Hard-negative mining utilities for Video-Text Matching (VTM).

Provides two strategies:
  1. In-batch mining  — uses the VTC similarity matrix from the current batch
  2. Epoch-level cache — (future) precompute all-pairs similarity once per epoch

The pipeline calls `mine()` each step with the already-computed L2-normalised
video and text embeddings from the VTC head, so there is zero extra cost.

Scheduling:
  For the first `warmup_epochs` epochs only random negatives are used
  (avoids noisy hard negatives from an untrained model).  After warmup,
  hard + random negatives are combined.
"""

import torch


class HardNegativeMiner:
    """
    Stateless in-batch hard-negative selector.

    Given [B, D] video and text embeddings, returns index tensors that
    the pipeline uses to re-pair videos with wrong texts for VTM.

    NOT an nn.Module — no learnable parameters.
    """

    def __init__(
        self,
        num_hard_negatives: int = 1,
        num_random_negatives: int = 1,
        warmup_epochs: int = 2,
    ):
        self.num_hard = num_hard_negatives
        self.num_random = num_random_negatives
        self.warmup_epochs = warmup_epochs

    @torch.no_grad()
    def mine(
        self,
        video_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        epoch: int = 0,
    ) -> dict:
        """
        Args:
            video_embeds: [B, D] L2-normalised pooled visual embeddings
            text_embeds:  [B, D] L2-normalised frozen text embeddings
            epoch:        current training epoch (for warmup scheduling)
        Returns:
            dict with keys:
                neg_text_idx   : [N_neg] indices into the batch's text axis
                neg_video_idx  : [N_neg] indices into the batch's video axis
                labels         : [B + N_neg] — 1 for positives, 0 for negatives
        """
        B = video_embeds.size(0)
        device = video_embeds.device

        # Cosine similarity [B, B]  (inputs are already L2-normed)
        sim = video_embeds @ text_embeds.T

        # Mask out diagonal (positive pairs) for negative selection
        sim_masked = sim.clone()
        sim_masked.fill_diagonal_(-float("inf"))

        use_hard = (epoch >= self.warmup_epochs)

        neg_text_indices = []
        neg_video_indices = []

        # ── hard negatives: most confusable non-matching text per video ──
        if use_hard and self.num_hard > 0:
            # For each video, pick the top-k most similar wrong texts
            hard_text = sim_masked.topk(self.num_hard, dim=1).indices  # [B, num_hard]
            for k in range(self.num_hard):
                neg_text_indices.append(hard_text[:, k])               # [B]
                neg_video_indices.append(torch.arange(B, device=device))

            # Symmetric: for each text, pick top-k most similar wrong videos
            hard_video = sim_masked.T.topk(self.num_hard, dim=1).indices
            for k in range(self.num_hard):
                neg_video_indices.append(hard_video[:, k])
                neg_text_indices.append(torch.arange(B, device=device))

        # ── random negatives: uniform sample from non-diagonal ───────────
        if self.num_random > 0:
            for _ in range(self.num_random):
                # Random permutation that avoids identity (no self-pairs)
                perm = self._random_non_identity_perm(B, device)
                neg_text_indices.append(perm)
                neg_video_indices.append(torch.arange(B, device=device))

        neg_text_idx = torch.cat(neg_text_indices)       # [N_neg]
        neg_video_idx = torch.cat(neg_video_indices)     # [N_neg]
        N_neg = neg_text_idx.size(0)

        # Labels: B positives (1) followed by N_neg negatives (0)
        labels = torch.cat([
            torch.ones(B, dtype=torch.long, device=device),
            torch.zeros(N_neg, dtype=torch.long, device=device),
        ])

        return {
            "neg_text_idx": neg_text_idx,
            "neg_video_idx": neg_video_idx,
            "labels": labels,
        }

    @staticmethod
    def _random_non_identity_perm(n: int, device: torch.device) -> torch.Tensor:
        """Return a permutation of [0..n-1] where perm[i] != i for all i."""
        for _ in range(100):  # retry until valid (almost always 1st try)
            perm = torch.randperm(n, device=device)
            if (perm != torch.arange(n, device=device)).all():
                return perm
        # Fallback: simple cyclic shift (always valid for n ≥ 2)
        return torch.roll(torch.arange(n, device=device), shifts=1)


# ──────────────────────── self-test ────────────────────────

if __name__ == "__main__":
    import torch.nn.functional as F

    B, D = 8, 768
    v = F.normalize(torch.randn(B, D), dim=-1)
    t = F.normalize(torch.randn(B, D), dim=-1)

    miner = HardNegativeMiner(num_hard_negatives=1, num_random_negatives=1, warmup_epochs=2)

    print("--- epoch 0 (warmup, random-only) ---")
    out0 = miner.mine(v, t, epoch=0)
    print(f"  neg_text_idx:  len={len(out0['neg_text_idx'])}")
    print(f"  neg_video_idx: len={len(out0['neg_video_idx'])}")
    print(f"  labels:        {out0['labels'].tolist()}")
    # warmup: only random negatives → B random negs
    assert out0["labels"].sum().item() == B, "should have B positives"
    n_neg_warmup = out0["neg_text_idx"].size(0)
    assert n_neg_warmup == B * 1, f"expected {B} random negs, got {n_neg_warmup}"

    print("\n--- epoch 3 (hard + random) ---")
    out3 = miner.mine(v, t, epoch=3)
    print(f"  neg_text_idx:  len={len(out3['neg_text_idx'])}")
    print(f"  labels:        {out3['labels'].tolist()}")
    # hard(v→t)=B, hard(t→v)=B, random=B → 3B negatives
    n_neg_full = out3["neg_text_idx"].size(0)
    assert n_neg_full == B * 3, f"expected {B*3} negs, got {n_neg_full}"

    # no self-pairs in negatives
    for i in range(n_neg_full):
        v_i = out3["neg_video_idx"][i].item()
        t_i = out3["neg_text_idx"][i].item()
        assert v_i != t_i, f"self-pair found at neg index {i}: v={v_i}, t={t_i}"

    print("\nAll hard-negative mining checks passed.")
