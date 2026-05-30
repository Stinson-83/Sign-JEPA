# src/data/spatial_pooling.py
"""
Spatial pooling over V-JEPA patch tokens.

V-JEPA2.1 outputs one embedding vector per ViT patch per clip:
    [N_clips, N_patches, D]   (e.g. [35, 196, 1408])

The pipeline downstream expects one vector per clip:
    [N_clips, D]              (e.g. [35, 1408])

SpatialPooler collapses the patch dimension.  The interface is intentionally
fixed — input is always [..., N_patches, D], output is always [..., D] — so
the surrounding code never changes when you upgrade the pooling strategy.

Currently supported pool_type values:
    "mean"   — average over all patch tokens  (default, fast, no parameters)

Planned extensions (not yet implemented):
    "cls"        — take the CLS token at index 0 (if V-JEPA exposes it)
    "max"        — max-pool over patches
    "attention"  — learnable single-query attention over patches
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpatialPooler(nn.Module):
    """
    Collapses the patch dimension of V-JEPA clip embeddings.

    Works on any leading batch dimensions:
        [N, P, D]      →  [N, D]       (single video, no batch)
        [B, N, P, D]   →  [B, N, D]   (batched, if ever used online)

    Args:
        pool_type: pooling strategy.  Only "mean" is active; extend _pool()
                   to add others without changing the constructor interface.
        embedding_dim: expected D — used only for the assertion in forward().
                       Pass None to skip the check.
    """

    SUPPORTED = ("mean",)

    def __init__(self, pool_type: str = "mean", embedding_dim: int | None = None):
        super().__init__()
        if pool_type not in self.SUPPORTED:
            raise ValueError(
                f"pool_type must be one of {self.SUPPORTED}, got '{pool_type}'. "
                "Add the new strategy to _pool() and SUPPORTED before using it."
            )
        self.pool_type = pool_type
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., N_patches, D]  — patch tokens from V-JEPA, any leading dims
        Returns:
            [..., D]                — one vector per clip
        """
        if x.dim() < 2:
            raise ValueError(f"Expected at least 2D tensor, got {x.dim()}D")
        if self.embedding_dim is not None:
            assert x.shape[-1] == self.embedding_dim, (
                f"Expected embedding dim {self.embedding_dim}, got {x.shape[-1]}"
            )
        assert not torch.isnan(x).any(), "NaN detected in input patch embeddings"

        out = self._pool(x)

        # Output dim must match input's last dim (D unchanged)
        assert out.shape[-1] == x.shape[-1], "pool changed embedding dim — bug"
        assert out.shape == x.shape[:-2] + x.shape[-1:], (
            f"Unexpected output shape {out.shape} for input {x.shape}"
        )
        return out

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        """Dispatch to the active pooling implementation."""
        if self.pool_type == "mean":
            return x.mean(dim=-2)   # average over N_patches, keep D
        # ── add new strategies here ─────────────────────────────────
        # elif self.pool_type == "cls":
        #     return x[..., 0, :]
        # elif self.pool_type == "max":
        #     return x.max(dim=-2).values
        raise NotImplementedError(self.pool_type)

    @classmethod
    def from_config(cls, cfg) -> "SpatialPooler":
        """Construct from a merged config namespace."""
        pool_type = getattr(cfg.data, "spatial_pool_type", "mean")
        embedding_dim = getattr(cfg.data, "embedding_dim", None)
        return cls(pool_type=pool_type, embedding_dim=embedding_dim)

    def extra_repr(self) -> str:
        return f"pool_type={self.pool_type!r}, embedding_dim={self.embedding_dim}"


if __name__ == "__main__":
    print("--- SpatialPooler self-test ---")

    pooler = SpatialPooler(pool_type="mean", embedding_dim=1408)

    # Single video: [N_clips, N_patches, D] → [N_clips, D]
    N, P, D = 35, 196, 1408
    x = torch.randn(N, P, D)
    out = pooler(x)
    assert out.shape == (N, D), f"Expected ({N}, {D}), got {out.shape}"
    print(f"  single video: {tuple(x.shape)} → {tuple(out.shape)}  ok")

    # Batched: [B, N, P, D] → [B, N, D]
    B = 4
    x_batch = torch.randn(B, N, P, D)
    out_batch = pooler(x_batch)
    assert out_batch.shape == (B, N, D), f"Expected ({B}, {N}, {D}), got {out_batch.shape}"
    print(f"  batched:      {tuple(x_batch.shape)} → {tuple(out_batch.shape)}  ok")

    # Mean pooling is correct
    manual = x[0].mean(dim=0)
    assert torch.allclose(out[0], manual), "mean pooling values wrong"
    print("  mean pooling value check: ok")

    # No gradient (used offline — but confirm it works in a grad context too)
    x_grad = torch.randn(N, P, D, requires_grad=True)
    out_grad = pooler(x_grad)
    out_grad.sum().backward()
    assert x_grad.grad is not None
    print("  gradient flow: ok")

    print("\nSpatialPooler: all checks passed.")
