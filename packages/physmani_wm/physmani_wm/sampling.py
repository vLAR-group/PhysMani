"""Sampling utilities for world-model initialization."""

from typing import List

import numpy as np

def sample_points(N: int, target_N: int) -> List[int]:
    """
    Uniformly samples target_N indices from range(N).
    If target_N >= N, sample with replacement.
    Otherwise, sample without replacement.
    """
    if target_N >= N:
        # Sample with replacement
        return np.random.choice(N, target_N, replace=True).tolist()
    else:
        # Sample without replacement
        return np.random.choice(N, target_N, replace=False).tolist()