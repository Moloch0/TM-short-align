from __future__ import annotations

import numpy as np

from ..tm_score.backend import (
    backend_info,
    compute_tm_score_details_native,
    compute_tm_scores_native,
)


_METRIC_MODES = {
    "tm_score": "classic",
    "tm_short": "short",
}


def _mode(metric: str) -> str:
    try:
        return _METRIC_MODES[metric]
    except KeyError as exc:
        raise ValueError(f"unsupported TM metric: {metric!r}") from exc


def compute_scores(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    metric: str,
    num_threads: int,
) -> np.ndarray:
    """Run the production fixed-correspondence score search."""

    return compute_tm_scores_native(
        coords_a,
        coords_b,
        mode=_mode(metric),
        minimum_fragment_length=2,
        num_threads=int(num_threads),
        scale_order="coarse_to_fine",
        scale_stride="1",
    )


def compute_details(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    metric: str,
    num_threads: int,
) -> dict[str, np.ndarray]:
    """Run the production detailed fixed-correspondence score search."""

    return compute_tm_score_details_native(
        coords_a,
        coords_b,
        mode=_mode(metric),
        minimum_fragment_length=2,
        num_threads=int(num_threads),
        scale_order="coarse_to_fine",
        scale_stride="1",
    )


__all__ = [
    "backend_info",
    "compute_details",
    "compute_scores",
    "compute_tm_score_details_native",
    "compute_tm_scores_native",
]
