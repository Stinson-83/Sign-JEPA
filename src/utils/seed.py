# src/utils/seed.py
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed all RNGs for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    set_seed(42)
    x = torch.randn(3)
    set_seed(42)
    y = torch.randn(3)
    assert torch.allclose(x, y), "seed not reproducible"
    print("seed.py: reproducibility check passed.")
