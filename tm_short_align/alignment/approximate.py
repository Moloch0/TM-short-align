"""Approximate TM-short correspondence-alignment implementation."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from ..coverage import Coverage
from ..dtypes import RESULT_DTYPE
from ..tm_short_align.backend import (
    align_batch,
    align_indexed_pairs,
    build_seed_bank,
)
from ..tm_short_align.models import AlignmentConfig
from .common import decode_correspondence, run_parallel_groups


def _result(
    query: np.ndarray,
    target: np.ndarray,
    output: dict[str, Any],
    index: int,
    *,
    metric: str,
    correspondence_mode: str,
    detail: bool,
) -> dict[str, Any]:
    if not detail:
        return {metric: float(output["tm_short"][index])}
    query_length = int(query.shape[0])
    target_length = int(target.shape[0])
    correspondence = decode_correspondence(
        int(output["query_mask"][index]),
        int(output["target_mask"][index]),
        query_length,
        target_length,
    )
    rotation = np.array(output["rotation"][index], copy=True)
    translation = np.array(output["translation"][index], copy=True)
    matched_length = int(output["matched_length"][index])
    return {
        metric: float(output["tm_short"][index]),
        "raw_tm": float(output["raw_tm"][index]),
        "rmsd": float(output["rmsd"][index]),
        "correspondence": correspondence,
        "matched_length": matched_length,
        "query_length": query_length,
        "target_length": target_length,
        "query_coverage": matched_length / query_length,
        "target_coverage": matched_length / target_length,
        "distances": np.array(
            output["distances"][index, :matched_length], copy=True
        ),
        "rotation": rotation,
        "translation": translation,
        "correspondence_mode": correspondence_mode,
        "solver": "approximate",
        "exact": False,
    }


def align_group(
    first: list[np.ndarray],
    second: list[np.ndarray],
    indices: list[int],
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    num_threads: int,
    correspondence_mode: str,
    detail: bool,
) -> dict[int, dict[str, Any]]:
    """Align one homogeneous ``(query_length, target_length)`` group."""

    if metric != "tm_short":
        raise ValueError("approximate alignment metric must be 'tm_short'")
    query_coordinates = np.stack([first[index] for index in indices])
    target_coordinates = np.stack([second[index] for index in indices])
    config = AlignmentConfig(
        coverage=coverage,
        min_matches=min_matches,
        alignment_mode=correspondence_mode,
        num_threads=num_threads,
    )
    output = align_batch(
        query_coordinates,
        target_coordinates,
        config=config,
    )
    results: dict[int, dict[str, Any]] = {}
    for local_index, global_index in enumerate(indices):
        results[global_index] = _result(
            first[global_index],
            second[global_index],
            output,
            local_index,
            metric=metric,
            correspondence_mode=correspondence_mode,
            detail=detail,
        )
    return results


def align_sparse_pairs(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
    lengths: np.ndarray,
    *,
    metric: str,
    coverage: Coverage,
    min_matches: int,
    num_threads: int,
    correspondence_mode: str,
    detail: bool,
) -> np.ndarray | list[dict[str, Any]]:
    """Align sparse indexed pairs while reusing each node's SeedBank."""

    if metric != "tm_short":
        raise ValueError("approximate alignment metric must be 'tm_short'")
    pair_count = int(pairs.shape[0])
    if pair_count == 0:
        return [] if detail else np.empty(0, dtype=RESULT_DTYPE)

    pair_groups: dict[tuple[int, int], list[int]] = {}
    for pair_index, (source_node, target_node) in enumerate(pairs):
        query_length = int(lengths[source_node])
        target_length = int(lengths[target_node])
        if query_length > 32 or target_length > 32:
            raise ValueError(
                "approximate correspondence alignment supports chain lengths <= 32"
            )
        minimum = max(
            3,
            min_matches,
            coverage.minimum_matches(query_length, target_length),
        )
        maximum = min(query_length, target_length, 25)
        if minimum > maximum:
            raise ValueError(
                "no legal TM-short correspondence for pair "
                f"{pair_index}: effective min_matches={minimum}, "
                f"maximum={maximum}"
            )
        pair_groups.setdefault((query_length, target_length), []).append(
            pair_index
        )

    used_nodes = np.unique(pairs.reshape(-1))
    local_index = np.full(lengths.size, -1, dtype=np.intp)
    prepared_inputs: list[tuple[int, np.ndarray]] = []
    for length in sorted({int(lengths[node]) for node in used_nodes}):
        nodes = used_nodes[lengths[used_nodes] == length]
        node_coordinates = np.stack([
            coordinates[offsets[node]:offsets[node + 1]]
            for node in nodes
        ])
        local_index[nodes] = np.arange(nodes.size, dtype=np.intp)
        prepared_inputs.append((length, node_coordinates))
    bank_tasks = [
        (
            int(node_coordinates.shape[0]),
            partial(build_seed_bank, node_coordinates),
        )
        for _, node_coordinates in prepared_inputs
    ]
    banks = run_parallel_groups(bank_tasks, num_threads=num_threads)
    prepared = {
        length: (node_coordinates, bank)
        for (length, node_coordinates), bank in zip(
            prepared_inputs, banks, strict=True
        )
    }

    prepared_groups: list[tuple[list[int], Any]] = []
    for (query_length, target_length), indices in pair_groups.items():
        pair_rows = np.asarray(indices, dtype=np.intp)
        source_nodes = pairs[pair_rows, 0]
        target_nodes = pairs[pair_rows, 1]
        query_coordinates, query_bank = prepared[query_length]
        target_coordinates, target_bank = prepared[target_length]
        source_indices = np.ascontiguousarray(local_index[source_nodes])
        target_indices = np.ascontiguousarray(local_index[target_nodes])

        def run_group(
            *,
            num_threads: int,
            query_coordinates: np.ndarray = query_coordinates,
            target_coordinates: np.ndarray = target_coordinates,
            source_indices: np.ndarray = source_indices,
            target_indices: np.ndarray = target_indices,
            query_bank: dict[str, Any] = query_bank,
            target_bank: dict[str, Any] = target_bank,
        ) -> dict[str, Any]:
            config = AlignmentConfig(
                coverage=coverage,
                min_matches=min_matches,
                alignment_mode=correspondence_mode,
                num_threads=num_threads,
            )
            return align_indexed_pairs(
                query_coordinates,
                target_coordinates,
                source_indices,
                target_indices,
                config=config,
                query_seed_bank=query_bank,
                target_seed_bank=target_bank,
            )

        prepared_groups.append((indices, run_group))

    group_outputs = run_parallel_groups(
        [(len(indices), task) for indices, task in prepared_groups],
        num_threads=num_threads,
    )
    if not detail:
        values = np.empty(pair_count, dtype=RESULT_DTYPE)
        for (indices, _), output in zip(
            prepared_groups, group_outputs, strict=True
        ):
            values[np.asarray(indices, dtype=np.intp)] = output["tm_short"]
        return values

    results: list[dict[str, Any] | None] = [None] * pair_count
    for (indices, _), output in zip(
        prepared_groups, group_outputs, strict=True
    ):
        for local_pair, global_pair in enumerate(indices):
            source_node = int(pairs[global_pair, 0])
            target_node = int(pairs[global_pair, 1])
            results[global_pair] = _result(
                coordinates[offsets[source_node]:offsets[source_node + 1]],
                coordinates[offsets[target_node]:offsets[target_node + 1]],
                output,
                local_pair,
                metric=metric,
                correspondence_mode=correspondence_mode,
                detail=True,
            )
    if any(result is None for result in results):
        raise RuntimeError("sparse alignment did not produce every requested pair")
    return [result for result in results if result is not None]


__all__ = ["align_group", "align_sparse_pairs"]
