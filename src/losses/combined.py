# src/losses/combined.py
"""
Combined Stage-1 Loss.

Weighted sum of the four Stage-1 objectives:
    L = w_vtc * L_VTC  +  w_vtm * L_VTM  +  w_vtg * L_VTG  +  w_jepa * L_JEPA

Weights are read from `stage1.loss_weights` in the config.
Setting any weight to 0.0 disables that loss (useful for ablations).
"""

import torch
import torch.nn as nn


class CombinedStage1Loss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        weights = cfg.stage1.loss_weights
        self.w_vtc  = getattr(weights, "vtc",  1.0)
        self.w_vtm  = getattr(weights, "vtm",  1.0)
        self.w_vtg  = getattr(weights, "vtg",  1.0)
        self.w_jepa = getattr(weights, "jepa", 1.0)

    def forward(self, loss_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """
        Args:
            loss_dict: {"vtc": tensor, "vtm": tensor, "vtg": tensor, "jepa": tensor}
                       Any key may be absent — it is simply skipped.
        Returns:
            total_loss : scalar tensor (for .backward())
            log_dict   : {str: float} individual weighted losses for logging
        """
        total = torch.tensor(0.0, device=self._device(loss_dict))
        log = {}

        for key, weight in [("vtc", self.w_vtc), ("vtm", self.w_vtm),
                            ("vtg", self.w_vtg), ("jepa", self.w_jepa)]:
            if key in loss_dict and weight > 0.0:
                weighted = weight * loss_dict[key]
                total = total + weighted
                log[f"loss_{key}"] = loss_dict[key].item()
                log[f"loss_{key}_weighted"] = weighted.item()

        log["loss_total"] = total.item()
        return total, log

    @staticmethod
    def _device(d: dict) -> torch.device:
        for v in d.values():
            if isinstance(v, torch.Tensor):
                return v.device
        return torch.device("cpu")


if __name__ == "__main__":
    import types

    cfg = types.SimpleNamespace(
        stage1=types.SimpleNamespace(
            loss_weights=types.SimpleNamespace(vtc=1.0, vtm=1.0, vtg=1.0, jepa=1.0)
        )
    )

    loss_fn = CombinedStage1Loss(cfg)
    dummy = {
        "vtc":  torch.tensor(2.0, requires_grad=True),
        "vtm":  torch.tensor(0.5, requires_grad=True),
        "vtg":  torch.tensor(3.0, requires_grad=True),
        "jepa": torch.tensor(1.0, requires_grad=True),
    }
    total, log = loss_fn(dummy)
    print(f"total={total.item():.2f}, log={log}")
    assert abs(total.item() - 6.5) < 1e-5
    assert total.requires_grad
    print("All combined loss checks passed.")
