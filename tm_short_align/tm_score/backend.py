from __future__ import annotations

import numpy as np

from ..dtypes import (
    COORD_DTYPE,
    DTYPE_CONTRACT_VERSION,
    FEATURE_DTYPE,
    POSE_DTYPE,
    RESULT_DTYPE,
    dtype_name,
)

try:
    from . import _native
except ImportError as exc:
    raise ImportError(
        "TM-short-align requires its C++ TM-score extension; rebuild the package"
    ) from exc


_REQUIRED_NATIVE_API = (
    "compute_tm_score_details_batch",
    "compute_tm_scores_batch",
    "map_short_scores",
    "short_score",
    "max_threads",
    "DTYPE_CONTRACT_VERSION",
    "COORD_DTYPE_NAME",
    "COORD_DTYPE_ITEMSIZE",
    "RESULT_DTYPE_NAME",
    "RESULT_DTYPE_ITEMSIZE",
)
if not all(hasattr(_native, name) for name in _REQUIRED_NATIVE_API):
    raise ImportError(
        "TM-short-align C++ TM-score extension is incomplete; rebuild the package"
    )
native_contract = (
    int(_native.DTYPE_CONTRACT_VERSION),
    str(_native.COORD_DTYPE_NAME),
    int(_native.COORD_DTYPE_ITEMSIZE),
)
python_contract = (
    DTYPE_CONTRACT_VERSION,
    dtype_name(COORD_DTYPE),
    COORD_DTYPE.itemsize,
)
if native_contract != python_contract:
    raise ImportError(
        "TM-short-align TM-score extension has a stale dtype contract: "
        f"native={native_contract}, python={python_contract}; rebuild the extension"
    )

native_result_contract = (
    str(_native.RESULT_DTYPE_NAME),
    int(_native.RESULT_DTYPE_ITEMSIZE),
)
python_result_contract = (
    dtype_name(RESULT_DTYPE),
    RESULT_DTYPE.itemsize,
)
if native_result_contract != python_result_contract:
    raise ImportError(
        "TM-short-align TM-score extension has a stale result dtype contract: "
        f"native={native_result_contract}, python={python_result_contract}; "
        "rebuild the extension"
    )


def compute_tm_scores_native(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    mode: str,
    minimum_fragment_length: int,
    num_threads: int,
    scale_order: str = "coarse_to_fine",
    scale_stride: str = "1",
) -> np.ndarray:
    return _native.compute_tm_scores_batch(
        coords_a,
        coords_b,
        str(mode),
        int(minimum_fragment_length),
        int(num_threads),
        str(scale_order),
        str(scale_stride),
    )


def compute_tm_score_details_native(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    mode: str,
    minimum_fragment_length: int,
    num_threads: int,
    scale_order: str = "coarse_to_fine",
    scale_stride: str = "1",
) -> dict[str, np.ndarray]:
    return _native.compute_tm_score_details_batch(
        coords_a,
        coords_b,
        str(mode),
        int(minimum_fragment_length),
        int(num_threads),
        str(scale_order),
        str(scale_stride),
    )


def backend_info() -> dict[str, object]:
    max_threads = int(_native.max_threads())
    return {
        "backend": "cpp",
        "dtypes": {
            "coordinates": dtype_name(COORD_DTYPE),
            "features": dtype_name(FEATURE_DTYPE),
            "results": dtype_name(RESULT_DTYPE),
            "pose": dtype_name(POSE_DTYPE),
        },
        "short_score_schema": str(_native.SHORT_SCORE_SCHEMA),
        "short_length_range": [
            int(_native.SHORT_MIN_LENGTH),
            int(_native.SHORT_MAX_LENGTH),
        ],
        "openmp": bool(_native.OPENMP_ENABLED),
        "default_threads": min(max_threads, 8),
        "max_threads": max_threads,
    }


__all__ = [
    "backend_info",
    "compute_tm_score_details_native",
    "compute_tm_scores_native",
]
