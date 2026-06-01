# src/models/projection.py
"""
Projection layer π: maps Q-Former query output → LM input embedding space.

Applied token-wise:  [B, Q, qformer_dim] → [B, Q, lm_dim]

When qformer_dim == lm_dim (the common case with mT5-base, both 768) a single
linear layer is used.  When dimensions differ a two-layer MLP with GELU is
inserted to bridge the gap without losing information.

Config fields read:
    cfg.model.projection.input_dim   (default 768)
    cfg.model.projection.output_dim  (default 768)
"""

import torch
import torch.nn as nn


class ProjectionLayer(nn.Module):
    """Token-wise linear/MLP projection connecting Q-Former to the LM.

    A LayerNorm is applied after the linear transform to keep the projected
    tokens in the same activation scale that the frozen LM encoder expects.
    Without this, a randomly initialised projection can push activations far
    outside the LM's residual-stream distribution, causing loss > random
    baseline in the first hundred steps of Stage-2 training.
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        if input_dim == output_dim:
            self.proj = nn.Linear(input_dim, output_dim)
        else:
            # Two-layer MLP when dims differ
            mid = max(input_dim, output_dim)
            self.proj = nn.Sequential(
                nn.Linear(input_dim, mid),
                nn.GELU(),
                nn.Linear(mid, output_dim),
            )
        self.norm = nn.LayerNorm(output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, Q, input_dim]
        Returns:
            [B, Q, output_dim]
        """
        assert x.dim() == 3, f"Expected [B, Q, D], got {x.dim()}D"
        assert x.size(-1) == self.input_dim, (
            f"Expected last dim {self.input_dim}, got {x.size(-1)}"
        )
        return self.norm(self.proj(x))

    @classmethod
    def from_config(cls, cfg) -> "ProjectionLayer":
        """Build from a merged config namespace."""
        proj_cfg = getattr(cfg.model, "projection", None)
        if proj_cfg is not None:
            input_dim = getattr(proj_cfg, "input_dim", 768)
            output_dim = getattr(proj_cfg, "output_dim", 768)
        else:
            input_dim = getattr(cfg.model, "query_dim", 768)
            output_dim = getattr(cfg.model, "lm_hidden_dim", 768)
        return cls(input_dim=input_dim, output_dim=output_dim)


if __name__ == "__main__":
    B, Q, D = 4, 32, 768

    print("--- same-dim (linear) ---")
    proj = ProjectionLayer(768, 768)
    x = torch.randn(B, Q, D)
    out = proj(x)
    assert out.shape == (B, Q, 768)
    print(f"  {tuple(x.shape)} → {tuple(out.shape)}  ok")

    print("--- cross-dim (MLP) ---")
    proj2 = ProjectionLayer(768, 1024)
    out2 = proj2(x)
    assert out2.shape == (B, Q, 1024)
    print(f"  {tuple(x.shape)} → {tuple(out2.shape)}  ok")

    # all parameters must require gradients (projection is trainable)
    assert all(p.requires_grad for p in proj.parameters()), "projection must be trainable"

    loss = out.mean()
    loss.backward()
    print("gradient flow: ok")
    print("projection.py: all checks passed.")
