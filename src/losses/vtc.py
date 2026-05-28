# src/losses/vtc.py
"""
Video-Text Contrastive (VTC) Loss.

Symmetric InfoNCE that aligns pooled Q-Former visual queries with
frozen text-encoder sentence embeddings in a shared space.

This is the sign-language analogue of BLIP-2's Image-Text Contrastive (ITC).

Interface:
    video_embeds : [B, D]  — L2-normalised pooled visual representation
    text_embeds  : [B, D]  — L2-normalised frozen text representation
    temperature  : learnable or fixed scalar
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VTCLoss(nn.Module):
    """
    L_VTC = 0.5 * ( CE_v2t + CE_t2v )

    where CE_v2t = CrossEntropy(sim_matrix / τ, labels)
    and labels = arange(B) (diagonal = positives).
    """

    def __init__(self, init_temperature: float = 0.07, learnable: bool = True):
        super().__init__()
        # log-scale parameterisation keeps τ > 0 without clamping
        self.log_temperature = nn.Parameter(
            torch.tensor(init_temperature).log(),
            requires_grad=learnable,
        )

    @property
    def temperature(self) -> torch.Tensor:
        # Clamp to prevent numerical instability (exp(log_t) in [0.01, 1.0])
        return self.log_temperature.exp().clamp(min=0.01, max=1.0)

    def forward(
        self,
        video_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            video_embeds: [B, D] — must be L2-normalised
            text_embeds:  [B, D] — must be L2-normalised
        Returns:
            Scalar loss tensor.
        """
        assert video_embeds.shape == text_embeds.shape, \
            f"Shape mismatch: video {video_embeds.shape} vs text {text_embeds.shape}"
        assert video_embeds.dim() == 2, f"Expected 2D, got {video_embeds.dim()}D"

        B = video_embeds.size(0)
        device = video_embeds.device

        # Cosine similarity matrix [B, B]
        sim = video_embeds @ text_embeds.T / self.temperature  # [B, B]

        # Positive pairs lie on the diagonal
        labels = torch.arange(B, device=device)

        # Symmetric cross-entropy
        loss_v2t = F.cross_entropy(sim, labels)
        loss_t2v = F.cross_entropy(sim.T, labels)

        return 0.5 * (loss_v2t + loss_t2v)


if __name__ == "__main__":
    print("--- VTC Loss self-test ---")
    B, D = 8, 768
    v = F.normalize(torch.randn(B, D), dim=-1)
    t = F.normalize(torch.randn(B, D), dim=-1)

    loss_fn = VTCLoss(init_temperature=0.07)
    loss = loss_fn(v, t)
    print(f"  VTC loss: {loss.item():.4f}")
    print(f"  temperature: {loss_fn.temperature.item():.4f}")
    assert loss.dim() == 0
    assert loss.requires_grad

    # Perfect alignment should give near-zero loss
    v_perfect = F.normalize(torch.randn(B, D), dim=-1)
    loss_perfect = loss_fn(v_perfect, v_perfect)
    print(f"  Perfect-match loss: {loss_perfect.item():.4f} (should be near 0)")

    print("All VTC loss checks passed.")
