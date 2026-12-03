"""Numeric contracts for coordinate storage and sensitive result values."""

from __future__ import annotations

import numpy as np


DTYPE_CONTRACT_VERSION = 2
COORD_DTYPE = np.dtype("<f4")
FEATURE_DTYPE = np.dtype("<f4")
RESULT_DTYPE = np.dtype("<f8")
POSE_DTYPE = np.dtype("<f8")


def dtype_name(dtype: np.dtype | type[np.generic] | str) -> str:
    return np.dtype(dtype).name


__all__ = [
    "COORD_DTYPE",
    "DTYPE_CONTRACT_VERSION",
    "FEATURE_DTYPE",
    "POSE_DTYPE",
    "RESULT_DTYPE",
    "dtype_name",
]
