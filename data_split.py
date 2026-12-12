"""Deterministic train/validation splitting helpers."""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Integral, Real

import numpy as np


def train_validation_indices(
    sample_count: int, validation_fraction: float = 0.2, seed: int = 113
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint shuffled training and validation indices."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, Integral) or sample_count < 2:
        raise ValueError("sample_count must be an integer of at least 2")
    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, Real)
        or not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("validation_fraction must be finite and between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    sample_count = int(sample_count)
    # Use the value's decimal representation so products that should be whole
    # numbers (for example, 0.29 * 100) do not lose a sample to float rounding.
    validation_size = int(Fraction(str(validation_fraction)) * sample_count)
    if validation_size < 1 or validation_size >= sample_count:
        raise ValueError("validation_fraction must leave at least one sample in each split")

    indices = np.random.default_rng(seed=int(seed)).permutation(sample_count)
    return indices[validation_size:], indices[:validation_size]
