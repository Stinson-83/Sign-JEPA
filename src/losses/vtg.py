# src/losses/vtg.py
"""
Video-grounded Text Generation (VTG) Loss.

Causal LM cross-entropy: Q-Former generates text conditioned on visual queries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VTGLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, lm_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lm_logits: [B, L, V] raw vocabulary logits
            labels:    [B, L]    target token IDs (-100 = ignore)
        Returns:
            Scalar loss.
        """
        assert lm_logits.dim() == 3, f"Expected [B, L, V], got {lm_logits.shape}"
        assert labels.dim() == 2, f"Expected [B, L], got {labels.shape}"

        # Shift: token t predicts token t+1
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        V = shift_logits.size(-1)
        return F.cross_entropy(
            shift_logits.view(-1, V),
            shift_labels.view(-1),
            ignore_index=-100,
            label_smoothing=self.label_smoothing,
        )


if __name__ == "__main__":
    print("--- VTG Loss self-test ---")
    B, L, V = 2, 20, 30522
    logits = torch.randn(B, L, V)
    labels = torch.randint(0, V, (B, L))
    labels[:, -5:] = -100

    loss_fn = VTGLoss()
    loss = loss_fn(logits, labels)
    print(f"  VTG loss: {loss.item():.4f}")
    assert loss.dim() == 0
    assert loss.requires_grad
    print("All VTG loss checks passed.")
