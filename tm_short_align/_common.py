from __future__ import annotations

from typing import Any

import numpy as np

from .coordinates import as_batch_coords


def _index_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if (
        array.dtype.kind == "u"
        and array.size
        and int(array.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{name} contains an index outside the int64 range")
    return np.require(array, dtype=np.int64, requirements=["C", "A"])


def coordinate_lists(
    coords_a: np.ndarray | list[np.ndarray],
    coords_b: np.ndarray | list[np.ndarray],
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]:
    """Normalize single, dense-batch, or heterogeneous coordinate inputs."""

    single = (
        isinstance(coords_a, np.ndarray)
        and isinstance(coords_b, np.ndarray)
        and coords_a.ndim == 2
        and coords_b.ndim == 2
    )
    first = as_batch_coords([coords_a] if single else coords_a)
    second = as_batch_coords([coords_b] if single else coords_b)
    if len(first) != len(second):
        raise ValueError(f"batch size mismatch: {len(first)} vs {len(second)}")
    for name, batch in (("coords_a", first), ("coords_b", second)):
        for index, coords in enumerate(batch):
            if not np.isfinite(coords).all():
                raise ValueError(f"{name}[{index}] contains non-finite coordinates")
    return single, first, second


def group_pair_indices(
    first: list[np.ndarray],
    second: list[np.ndarray],
) -> dict[tuple[int, int], list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for index, (coords_a, coords_b) in enumerate(zip(first, second, strict=True)):
        key = (int(coords_a.shape[0]), int(coords_b.shape[0]))
        groups.setdefault(key, []).append(index)
    return groups


def sparse_coordinate_nodes(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate flat sparse coordinates and indexed node pairs."""

    values = np.asarray(coordinates)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise TypeError("coordinates must contain real numbers")
    values = np.require(values, dtype=np.float32, requirements=["C", "A"])
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(
            "coordinates must have shape (total_points, 3), "
            f"got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("coordinates contains non-finite values")

    boundaries = _index_array(offsets, "offsets")
    if boundaries.ndim != 1 or boundaries.size < 1:
        raise ValueError("offsets must have shape (node_count + 1,)")
    if boundaries[0] != 0 or boundaries[-1] != values.shape[0]:
        raise ValueError("offsets must span the coordinate array")
    lengths = np.diff(boundaries)
    if np.any(lengths <= 0):
        raise ValueError(
            "offsets must describe nonempty nodes in increasing order"
        )

    pair_indices = _index_array(pairs, "pairs")
    if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
        raise ValueError("pairs must have shape (pair_count, 2)")
    node_count = boundaries.size - 1
    if pair_indices.size:
        if int(pair_indices.min()) < 0 or int(pair_indices.max()) >= node_count:
            raise ValueError("pairs contains an out-of-range node index")
    return values, boundaries, pair_indices, lengths


def stack_if_uniform(values: list[np.ndarray]) -> list[np.ndarray] | np.ndarray:
    if not values:
        return values
    shape = values[0].shape
    if all(value.shape == shape for value in values):
        return np.stack(values)
    return values


def pack_values(values: list[Any]) -> Any:
    """Pack homogeneous scalars/arrays while preserving heterogeneous arrays."""

    if not values:
        return np.empty(0)
    if all(np.ndim(value) == 0 for value in values):
        return np.asarray(values)
    arrays = [np.asarray(value) for value in values]
    return stack_if_uniform(arrays)


def unwrap_detail(detail: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, value in detail.items():
        if isinstance(value, dict):
            output[name] = unwrap_detail(value)
        elif isinstance(value, np.ndarray) and value.ndim >= 1:
            item = value[0]
            output[name] = item.item() if isinstance(item, np.generic) else item
        elif isinstance(value, list):
            output[name] = value[0]
        else:
            output[name] = value
    return output


__all__ = [
    "coordinate_lists",
    "group_pair_indices",
    "pack_values",
    "sparse_coordinate_nodes",
    "stack_if_uniform",
    "unwrap_detail",
]
