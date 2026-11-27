"""Seeding helpers so every run and every evaluation episode can be replayed."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch in one call."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


def derive_seed(base: int, *parts: int) -> int:
    """Stable child seed from a base seed and integer parts (no Python hash randomness)."""
    seq = np.random.SeedSequence([base, *parts])
    return int(seq.generate_state(1)[0])
