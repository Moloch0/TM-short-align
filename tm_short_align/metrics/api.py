from __future__ import annotations

from typing import Any

import numpy as np

from .._common import (
    coordinate_lists,
    group_pair_indices,
    pack_values,
    unwrap_detail,
)
from ..dtypes import RESULT_DTYPE
from ..tm_score.core import SHORT_MAX_LENGTH, SHORT_MIN_LENGTH
from .backend import backend_info, compute_details, compute_scores


_VALID_METRICS = frozenset(("tm_score", "tm_short"))

_DETAIL_FLOAT_FIELDS = (
    "effective_count",
    "top3_sum",
    "remainder_sum",
    "participation_ratio",
    "top3_fraction",
)
_DETAIL_INT_FIELDS = (
    "winning_seed_length",
    "winning_seed_start",
    "winning_seed_end",
    "winning_refinement_iteration",
    "winning_support_size",
    "seed_count",
    "transition_evaluations",
    "cross_seed_cache_hits",
    "same_seed_cycle_hits",
)


def _empty_metric_details(metric: str) -> dict[str, Any]:
    output: dict[str, Any] = {
        metric: np.empty(0, dtype=RESULT_DTYPE),
        **{
            name: np.empty(0, dtype=RESULT_DTYPE)
            for name in _DETAIL_FLOAT_FIELDS
        },
        "distances": [],
        "weights": [],
        "rotation": np.empty((0, 3, 3), dtype=RESULT_DTYPE),
        "translation": np.empty((0, 3), dtype=RESULT_DTYPE),
        "diagnostics": {
            name: np.empty(0, dtype=np.int32)
            for name in _DETAIL_INT_FIELDS
        },
    }
    if metric == "tm_short":
        output.update({
            "raw_tm": np.empty(0, dtype=RESULT_DTYPE),
            "third_point_background": np.empty(0, dtype=RESULT_DTYPE),
            "rigid_background": np.empty(0, dtype=RESULT_DTYPE),
            "d0": np.empty(0, dtype=RESULT_DTYPE),
        })
    return output


def metric_names(metric: str | tuple[str, ...]) -> tuple[str, ...]:
    """Validate and de-duplicate requested public metric names."""

    if isinstance(metric, str):
        names = (metric,)
    elif isinstance(metric, tuple):
        if not all(isinstance(name, str) for name in metric):
            raise TypeError("metric tuple members must be strings")
        names = tuple(dict.fromkeys(metric))
        if not names:
            raise ValueError("metric tuple cannot be empty")
    else:
        raise TypeError("metric must be a string or tuple of strings")
    invalid = set(names) - _VALID_METRICS
    if invalid:
        raise ValueError(f"unsupported TM metrics: {sorted(invalid)}")
    return names


def _metric_batch(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    metric: str,
    *,
    num_threads: int,
) -> np.ndarray:
    return np.asarray(
        compute_scores(
            coords_a,
            coords_b,
            metric=metric,
            num_threads=num_threads,
        ),
        dtype=RESULT_DTYPE,
    )


def _validate_fixed_length(length: int, metric: str) -> None:
    if metric == "tm_short" and not SHORT_MIN_LENGTH <= length <= SHORT_MAX_LENGTH:
        raise ValueError(
            "TM-short fixed correspondence length must be in "
            f"[{SHORT_MIN_LENGTH}, {SHORT_MAX_LENGTH}]"
        )
    if metric == "tm_score" and length <= 0:
        raise ValueError("TM-score fixed correspondence length must be positive")


def _details_for_metric(
    first: list[np.ndarray],
    second: list[np.ndarray],
    *,
    metric: str,
    num_threads: int,
) -> dict[str, Any]:
    size = len(first)
    if size == 0:
        return _empty_metric_details(metric)
    collected: dict[str, list[Any]] = {metric: [None] * size}
    for (length_a, length_b), indices in group_pair_indices(first, second).items():
        if length_a != length_b:
            raise ValueError(
                "fixed correspondence requires equal-length coordinates, "
                f"got {length_a} vs {length_b}"
            )
        _validate_fixed_length(length_a, metric)
        batch_a = np.stack([first[index] for index in indices])
        batch_b = np.stack([second[index] for index in indices])
        group = compute_details(
            batch_a,
            batch_b,
            metric=metric,
            num_threads=num_threads,
        )
        for name, values in group.items():
            if name == "score":
                output_name = metric
            else:
                output_name = name
            slots = collected.setdefault(output_name, [None] * size)
            for local_index, global_index in enumerate(indices):
                value = values[local_index]
                slots[global_index] = (
                    value.item()
                    if np.ndim(value) == 0
                    else np.array(value, copy=True)
                )
    packed = {
        name: pack_values(values)
        for name, values in collected.items()
        if all(value is not None for value in values)
    }
    packed["diagnostics"] = {
        name: np.asarray(packed.pop(name), dtype=np.int32)
        for name in _DETAIL_INT_FIELDS
    }
    return packed


def _fixed_correspondence(
    first: list[np.ndarray],
    second: list[np.ndarray],
    metrics: tuple[str, ...],
    *,
    detail: bool,
    num_threads: int,
) -> dict[str, Any]:
    if detail:
        return {
            metric: _details_for_metric(
                first,
                second,
                metric=metric,
                num_threads=num_threads,
            )
            for metric in metrics
        }

    output = {
        metric: np.empty(len(first), dtype=RESULT_DTYPE)
        for metric in metrics
    }
    for (length_a, length_b), indices in group_pair_indices(first, second).items():
        if length_a != length_b:
            raise ValueError(
                "fixed correspondence requires equal-length coordinates, "
                f"got {length_a} vs {length_b}"
            )
        for metric in metrics:
            _validate_fixed_length(length_a, metric)
        batch_a = np.stack([first[index] for index in indices])
        batch_b = np.stack([second[index] for index in indices])
        pair_indices = np.asarray(indices, dtype=np.intp)
        for metric in metrics:
            output[metric][pair_indices] = _metric_batch(
                batch_a,
                batch_b,
                metric,
                num_threads=num_threads,
            )
    return output


def tm_score(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
    *,
    metric: str | tuple[str, ...] = "tm_score",
    detail: bool = False,
    num_threads: int = 0,
) -> Any:
    """Compute fixed-correspondence TM-score or TM-short metrics.

    Single coordinate pairs, dense batches, and heterogeneous batches use the
    same public entry point. Algorithm search schedules are production policy
    and are not part of the public API.
    """

    metrics = metric_names(metric)
    if not isinstance(detail, bool):
        raise TypeError("detail must be boolean")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int):
        raise TypeError("num_threads must be an integer")
    if num_threads < 0:
        raise ValueError("num_threads must be nonnegative")

    single, first, second = coordinate_lists(coords_a, coords_b)
    output = _fixed_correspondence(
        first,
        second,
        metrics,
        detail=detail,
        num_threads=num_threads,
    )
    if detail:
        if len(metrics) == 1:
            details = output[metrics[0]]
            return unwrap_detail(details) if single else details
        if single:
            return {
                name: unwrap_detail(output[name])
                for name in metrics
            }
        return output
    if len(metrics) == 1:
        values = output[metrics[0]]
        return float(values[0]) if single else values
    if single:
        return {name: float(output[name][0]) for name in metrics}
    return {name: output[name] for name in metrics}


__all__ = ["backend_info", "metric_names", "tm_score"]
