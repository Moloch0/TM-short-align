from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from typing import TypeVar

import numpy as np

from .._common import stack_if_uniform, unwrap_detail
from ..dtypes import POSE_DTYPE, RESULT_DTYPE
from ..tm_short_align.backend import max_threads


_Result = TypeVar("_Result")


def run_parallel_groups(
    tasks: Sequence[tuple[int, Callable[..., _Result]]],
    *,
    num_threads: int,
) -> list[_Result]:
    """Run independent native groups under one shared OpenMP thread budget."""

    if not tasks:
        return []
    available = max_threads()
    requested = min(available, 8) if num_threads == 0 else num_threads
    total_work = sum(max(int(work_items), 1) for work_items, _ in tasks)
    budget = max(1, min(requested, available, total_work))
    if len(tasks) == 1:
        return [tasks[0][1](num_threads=budget)]

    task_count = len(tasks)
    worker_count = min(task_count, budget)
    if worker_count == 1:
        return [task(num_threads=1) for _, task in tasks]
    if task_count > budget:
        allocations = [1] * task_count
    else:
        weights = [max(int(work_items), 1) for work_items, _ in tasks]
        allocations = [1] * task_count
        for _ in range(budget - task_count):
            index = max(
                range(task_count),
                key=lambda item: weights[item] / allocations[item],
            )
            allocations[index] += 1

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(task, num_threads=allocation)
            for (_, task), allocation in zip(tasks, allocations, strict=True)
        ]
        return [future.result() for future in futures]


def decode_correspondence(
    query_mask: int,
    target_mask: int,
    query_length: int,
    target_length: int,
) -> np.ndarray:
    query_indices = [
        index for index in range(query_length) if query_mask & (1 << index)
    ]
    target_indices = [
        index for index in range(target_length) if target_mask & (1 << index)
    ]
    if len(query_indices) != len(target_indices):
        raise RuntimeError("native correspondence masks have unequal cardinality")
    return np.asarray(
        list(zip(query_indices, target_indices)), dtype=np.int32
    ).reshape(-1, 2)


def pack_alignment_results(
    results: list[dict[str, Any]],
    *,
    metric: str,
    detail: bool,
    single: bool,
) -> Any:
    if not results:
        values = np.empty(0, dtype=RESULT_DTYPE)
        if not detail:
            return values
        return {
            metric: values,
            "raw_tm": np.empty(0, dtype=RESULT_DTYPE),
            "rmsd": np.empty(0, dtype=RESULT_DTYPE),
            "correspondence": [],
            "matched_length": np.empty(0, dtype=np.int32),
            "query_length": np.empty(0, dtype=np.int32),
            "target_length": np.empty(0, dtype=np.int32),
            "query_coverage": np.empty(0, dtype=np.float64),
            "target_coverage": np.empty(0, dtype=np.float64),
            "distances": [],
            "rotation": np.empty((0, 3, 3), dtype=POSE_DTYPE),
            "translation": np.empty((0, 3), dtype=POSE_DTYPE),
            "correspondence_mode": np.empty(0, dtype=object),
            "solver": np.empty(0, dtype=object),
            "exact": np.empty(0, dtype=np.bool_),
        }
    values = np.asarray(
        [result[metric] for result in results], dtype=RESULT_DTYPE
    )
    if not detail:
        return float(values[0]) if single else values
    output: dict[str, Any] = {
        metric: values,
        "raw_tm": np.asarray(
            [result["raw_tm"] for result in results], dtype=RESULT_DTYPE
        ),
        "rmsd": np.asarray(
            [result["rmsd"] for result in results], dtype=RESULT_DTYPE
        ),
        "correspondence": stack_if_uniform(
            [result["correspondence"] for result in results]
        ),
        "matched_length": np.asarray(
            [result["matched_length"] for result in results], dtype=np.int32
        ),
        "query_length": np.asarray(
            [result["query_length"] for result in results], dtype=np.int32
        ),
        "target_length": np.asarray(
            [result["target_length"] for result in results], dtype=np.int32
        ),
        "query_coverage": np.asarray(
            [result["query_coverage"] for result in results], dtype=np.float64
        ),
        "target_coverage": np.asarray(
            [result["target_coverage"] for result in results], dtype=np.float64
        ),
        "distances": stack_if_uniform(
            [result["distances"] for result in results]
        ),
        "rotation": np.stack([result["rotation"] for result in results]),
        "translation": np.stack([result["translation"] for result in results]),
        "correspondence_mode": np.asarray(
            [result["correspondence_mode"] for result in results], dtype=object
        ),
        "solver": np.asarray(
            [result["solver"] for result in results], dtype=object
        ),
        "exact": np.asarray(
            [result["exact"] for result in results], dtype=np.bool_
        ),
    }
    return unwrap_detail(output) if single else output


__all__ = [
    "decode_correspondence",
    "pack_alignment_results",
    "run_parallel_groups",
]
