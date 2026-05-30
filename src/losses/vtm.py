# src/losses/vtm.py
"""
Video-Text Matching (VTM) Loss.

Binary classification: given a (video, text) pair that was passed through the
Q-Former in multimodal mode, predict whether they match (positive) or not
(negative).

The pipeline is responsible for:
  1. Running the Q-Former with positive pairs  → multimodal_output
  2. Mining hard negatives using VTC sim scores
  3. Running the Q-Former with negative pairs  → multimodal_output
  4. Concatenating outputs and labels
  5. Calling this loss with the logits and labels

This loss module is intentionally simple: it only computes the BCE.
Hard negative mining logic belongs in the pipeline or trainer.

Interface:
    logits : [N, 2]  — from a 2-class linear head on the multimodal output
    labels : [N]     — 1 = matched, 0 = not matched
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VTMLoss(nn.Module):
    """
    L_VTM = CrossEntropy(logits, labels)

    where logits come from a 2-class matching head applied to the
    first query token of the multimodal Q-Former output.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [N, 2] — raw (un-softmaxed) matching scores
            labels: [N]    — binary labels (1 = positive, 0 = negative)
        Returns:
            Scalar loss tensor.
        """
        assert logits.dim() == 2 and logits.size(1) == 2, \
            f"Expected logits [N, 2], got {logits.shape}"
        assert labels.dim() == 1, f"Expected labels [N], got {labels.shape}"
        assert logits.size(0) == labels.size(0), \
            f"Batch mismatch: logits {logits.size(0)} vs labels {labels.size(0)}"

        return F.cross_entropy(logits, labels.long())


if __name__ == "__main__":
    print("--- VTM Loss self-test ---")
    N = 12
    logits = torch.randn(N, 2)
    labels = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])

    loss_fn = VTMLoss()
    loss = loss_fn(logits, labels)
    print(f"  VTM loss: {loss.item():.4f}")
    assert loss.dim() == 0

    # requires_grad only flows through if inputs require grad
    logits_g = torch.randn(N, 2, requires_grad=True)
    loss_g = loss_fn(logits_g, labels)
    assert loss_g.requires_grad

    print("All VTM loss checks passed.")
