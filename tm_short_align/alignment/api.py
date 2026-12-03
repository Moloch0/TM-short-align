from __future__ import annotations

from typing import Any

import numpy as np

from .._common import (
    coordinate_lists,
    group_pair_indices,
    sparse_coordinate_nodes,
)
from ..coverage import Coverage, CoverageLike
from ..metrics.api import metric_names
from ..tm_score.core import SHORT_MAX_LENGTH, SHORT_MIN_LENGTH
from .approximate import (
    align_group as align_approximate_group,
    align_sparse_pairs,
)
from .common import pack_alignment_results


def _options(
    *,
    correspondence: str,
    solver: str,
    metric: str,
    detail: bool,
    coverage: CoverageLike,
    min_matches: int,
    num_threads: int,
) -> tuple[str, bool, Coverage]:
    metrics = metric_names(metric)
    if len(metrics) != 1:
        raise ValueError("alignment requires exactly one objective metric")
    objective = metrics[0]
    if correspondence not in {"ordered", "gapless"}:
        raise ValueError("correspondence must be 'ordered' or 'gapless'")
    if solver != "approximate":
        raise ValueError("solver must be 'approximate'")
    if objective != "tm_short":
        raise ValueError("alignment metric must be 'tm_short'")
    if not isinstance(detail, bool):
        raise TypeError("detail must be boolean")
    if isinstance(min_matches, bool) or not isinstance(min_matches, int):
        raise TypeError("min_matches must be an integer")
    if not SHORT_MIN_LENGTH <= min_matches <= SHORT_MAX_LENGTH:
        raise ValueError(
            f"min_matches must satisfy {SHORT_MIN_LENGTH} <= value <= "
            f"{SHORT_MAX_LENGTH}"
        )
    if isinstance(num_threads, bool) or not isinstance(num_threads, int):
        raise TypeError("num_threads must be an integer")
    if num_threads < 0:
        raise ValueError("num_threads must be nonnegative")
    return objective, detail, Coverage.parse(coverage)


def align(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
    *,
    correspondence: str = "ordered",
    solver: str = "approximate",
    metric: str = "tm_short",
    detail: bool = False,
    coverage: CoverageLike = 0.8,
    min_matches: int = 3,
    num_threads: int = 0,
) -> Any:
    """Optimize an ordered or gapless TM-short correspondence."""

    objective, detail, resolved_coverage = _options(
        correspondence=correspondence,
        solver=solver,
        metric=metric,
        detail=detail,
        coverage=coverage,
        min_matches=min_matches,
        num_threads=num_threads,
    )
    single, first, second = coordinate_lists(coords_a, coords_b)
    results: list[dict[str, Any] | None] = [None] * len(first)
    for indices in group_pair_indices(first, second).values():
        grouped = align_approximate_group(
            first,
            second,
            indices,
            metric=objective,
            coverage=resolved_coverage,
            min_matches=min_matches,
            num_threads=num_threads,
            correspondence_mode=correspondence,
            detail=detail,
        )
        for index, result in grouped.items():
            results[index] = result
    if any(result is None for result in results):
        raise RuntimeError("correspondence alignment did not produce every requested result")
    return pack_alignment_results(
        [result for result in results if result is not None],
        metric=objective,
        detail=detail,
        single=single,
    )


def align_pairs(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
    *,
    correspondence: str = "ordered",
    solver: str = "approximate",
    metric: str = "tm_short",
    detail: bool = False,
    coverage: CoverageLike = 0.8,
    min_matches: int = 3,
    num_threads: int = 0,
) -> Any:
    """Align sparse indexed node pairs with reusable per-node features.

    ``coordinates[offsets[i]:offsets[i + 1]]`` defines node ``i`` and each
    row of ``pairs`` contains a query and target node index. Results follow
    input pair order. Nodes may have heterogeneous lengths.
    """

    objective, detail, resolved_coverage = _options(
        correspondence=correspondence,
        solver=solver,
        metric=metric,
        detail=detail,
        coverage=coverage,
        min_matches=min_matches,
        num_threads=num_threads,
    )
    values, boundaries, pair_indices, lengths = sparse_coordinate_nodes(
        coordinates, offsets, pairs
    )
    results = align_sparse_pairs(
        values,
        boundaries,
        pair_indices,
        lengths,
        metric=objective,
        coverage=resolved_coverage,
        min_matches=min_matches,
        num_threads=num_threads,
        correspondence_mode=correspondence,
        detail=detail,
    )
    if not detail:
        return results
    return pack_alignment_results(
        results,
        metric=objective,
        detail=detail,
        single=False,
    )


__all__ = ["align", "align_pairs"]
