"""Reproducibility helpers for DoubtNet.

Fixes random number generator seeds across Python's ``random``, NumPy, and PyTorch
so experiments can be repeated with the same starting randomness.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix seeds for ``random``, NumPy, and PyTorch.

    Args:
        seed: Non-negative integer seed value.
        deterministic: If True, ask PyTorch/cuDNN to prefer deterministic
            algorithms where available. Useful for reproducibility, though
            some GPU operations can be slightly slower.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
