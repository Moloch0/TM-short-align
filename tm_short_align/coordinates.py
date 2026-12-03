from __future__ import annotations

from typing import Iterable

import numpy as np

from .dtypes import COORD_DTYPE


def as_single_coords(coords: np.ndarray) -> np.ndarray:
    raw = np.asarray(coords)
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError("coords must contain real numbers")
    array = np.asarray(raw, dtype=COORD_DTYPE, order="C")
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"coords must have shape (n, 3), got {array.shape}")
    return array


def as_batch_coords(coords_batch: np.ndarray | Iterable[np.ndarray]) -> list[np.ndarray]:
    if isinstance(coords_batch, np.ndarray):
        if not np.issubdtype(coords_batch.dtype, np.number) or np.iscomplexobj(
            coords_batch
        ):
            raise TypeError("coords batch must contain real numbers")
        array = np.asarray(coords_batch, dtype=COORD_DTYPE, order="C")
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"coords batch must have shape (batch, n, 3), got {array.shape}")
        return [array[index] for index in range(array.shape[0])]
    try:
        iterator = iter(coords_batch)
    except TypeError as exc:
        raise TypeError("coords batch must be an iterable of real arrays") from exc
    return [as_single_coords(coords) for coords in iterator]


__all__ = [
    "as_batch_coords",
    "as_single_coords",
]
