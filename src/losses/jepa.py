# src/losses/jepa.py
"""
JEPA Latent Alignment Loss.

Measures how well the JEPAPredictor's output (Ŝ_Y) matches the frozen
text encoder's sentence embedding (S_Y).

Supports two variants controlled by `loss_type` in stage1.yaml:
  - "mse"    : Mean Squared Error  (default)
  - "cosine" : 1 − cosine_similarity, averaged over the batch

Interface:
    s_y_hat : [B, D]  — from JEPAPredictor(query_output)
    s_y     : [B, D]  — from FrozenTextEncoder(text_list)["target_embedding"]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class JEPALoss(nn.Module):
    """
    L_JEPA = ‖ Ŝ_Y − S_Y ‖²   (MSE)
         or = 1 − cos(Ŝ_Y, S_Y) (cosine)
    """

    def __init__(self, loss_type: str = "mse"):
        super().__init__()
        assert loss_type in ("mse", "cosine"), \
            f"jepa.loss_type must be 'mse' or 'cosine', got '{loss_type}'"
        self.loss_type = loss_type

    def forward(
        self,
        s_y_hat: torch.Tensor,
        s_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            s_y_hat: [B, D] predicted text embedding (from predictor, trainable)
            s_y:     [B, D] target text embedding    (from frozen text encoder)
        Returns:
            Scalar loss tensor.
        """
        assert s_y_hat.shape == s_y.shape, \
            f"Shape mismatch: s_y_hat {s_y_hat.shape} vs s_y {s_y.shape}"
        assert not torch.isnan(s_y_hat).any(), "NaN in predictor output"
        assert not torch.isnan(s_y).any(), "NaN in text target"

        if self.loss_type == "mse":
            return F.mse_loss(s_y_hat, s_y)

        # cosine: 1 − mean(cos_sim)
        cos_sim = F.cosine_similarity(s_y_hat, s_y, dim=-1)  # [B]
        return (1.0 - cos_sim).mean()


if __name__ == "__main__":
    print("--- JEPA Loss self-test ---")
    B, D = 4, 768
    pred = torch.randn(B, D)
    target = torch.randn(B, D)

    for mode in ("mse", "cosine"):
        loss_fn = JEPALoss(loss_type=mode)
        loss = loss_fn(pred, target)
        print(f"  {mode}: {loss.item():.4f}")
        assert loss.dim() == 0, "Loss must be scalar"
        assert loss.requires_grad, "Loss must be differentiable"

    print("All JEPA loss checks passed.")
