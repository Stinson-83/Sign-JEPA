# src/utils/logging.py
"""
Unified logging helper: Python console + optional wandb.

Usage:
    logger = Logger(cfg.stage1)          # cfg.stage1 has wandb_project / wandb_run_name
    logger.log({"loss_total": 1.2}, step=100)
    logger.finish()
"""
import logging
import sys
from types import SimpleNamespace
from typing import Any


_log = logging.getLogger(__name__)


class Logger:
    """Wraps console logging and optional wandb in a single interface."""

    def __init__(self, cfg, enabled: bool = True, rank: int = 0):
        """
        Args:
            cfg:      config namespace that may carry wandb_project / wandb_run_name
            enabled:  set False to silence all output (useful for non-primary DDP ranks)
            rank:     only rank-0 logs
        """
        self.enabled = enabled and (rank == 0)
        self._wandb = None

        if not self.enabled:
            return

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(levelname)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[logging.StreamHandler(sys.stdout)],
            force=True,
        )

        project = getattr(cfg, "wandb_project", None)
        if project:
            try:
                import wandb
                run_name = getattr(cfg, "wandb_run_name", None)
                self._wandb = wandb.init(
                    project=project,
                    name=run_name,
                    config=_ns_to_dict(cfg),
                    resume="allow",
                )
                _log.info(f"wandb run: {self._wandb.url}")
            except ImportError:
                _log.warning("wandb not installed — console-only logging")
            except Exception as exc:
                _log.warning(f"wandb init failed ({exc}) — console-only logging")

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log a dict of scalar metrics to console and wandb."""
        if not self.enabled:
            return
        parts = []
        for k, v in metrics.items():
            if isinstance(v, float):
                # LR is tiny (e.g. 1e-5) — use scientific notation so it never shows as 0.0000
                fmt = f"{k}={v:.2e}" if "lr" in k else f"{k}={v:.4f}"
            else:
                fmt = f"{k}={v}"
            parts.append(fmt)

        prefix = f"step={step}  " if step is not None else ""
        _log.info(prefix + "  ".join(parts))
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def info(self, msg: str) -> None:
        if self.enabled:
            _log.info(msg)

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()


def _ns_to_dict(obj: Any) -> Any:
    """Recursively convert SimpleNamespace → plain dict (for wandb.config)."""
    if isinstance(obj, SimpleNamespace):
        return {k: _ns_to_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, list):
        return [_ns_to_dict(x) for x in obj]
    return obj


if __name__ == "__main__":
    import types
    cfg = types.SimpleNamespace(wandb_project=None, wandb_run_name=None)
    logger = Logger(cfg, enabled=True)
    logger.info("hello from Logger")
    logger.log({"loss_total": 2.5, "loss_vtc": 0.8}, step=1)
    logger.finish()
    print("logging.py: ok")
