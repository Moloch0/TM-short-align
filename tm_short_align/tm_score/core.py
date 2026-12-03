from __future__ import annotations

import numpy as np

from . import _native


SHORT_MIN_LENGTH = int(_native.SHORT_MIN_LENGTH)
SHORT_MAX_LENGTH = int(_native.SHORT_MAX_LENGTH)
SHORT_SCORE_D0 = float(_native.SHORT_SCORE_D0)
SHORT_SCORE_SCHEMA = str(_native.SHORT_SCORE_SCHEMA)


def _integer_scalar(value: object, name: str) -> int:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an integer")
    return int(array)


def standard_scale(length: int) -> float:
    resolved = _integer_scalar(length, "length")
    if resolved <= 0:
        raise ValueError("TM-score length must be positive")
    return float(_native.standard_scale(resolved))


def _short_length(length: object) -> int:
    resolved = _integer_scalar(length, "length")
    if not SHORT_MIN_LENGTH <= resolved <= SHORT_MAX_LENGTH:
        raise ValueError(
            f"TM-short length must satisfy {SHORT_MIN_LENGTH} <= length <= "
            f"{SHORT_MAX_LENGTH}"
        )
    return resolved


def short_third_background(length: int) -> float:
    """Return the modeled third-point background at fixed d0=0.5 Å."""

    return float(_native.short_third_background(_short_length(length)))


def short_rigid_background(length: int) -> float:
    """Return the modeled two-point plus third-point rigid background."""

    return float(_native.short_rigid_background(_short_length(length)))


def short_score(
    raw_tm: np.ndarray | float,
    length: np.ndarray | int,
) -> np.ndarray | float:
    """Map fixed-d0 raw TM values to production TM-short."""

    raw_values = np.asarray(raw_tm)
    if not np.issubdtype(raw_values.dtype, np.number) or np.iscomplexobj(
        raw_values
    ):
        raise TypeError("raw_tm must contain real numbers")
    length_values = np.asarray(length)
    if length_values.dtype.kind not in "iu":
        raise TypeError("length must contain integers")
    try:
        raw_values, length_values = np.broadcast_arrays(
            np.asarray(raw_values, dtype=np.float64), length_values
        )
    except ValueError as exc:
        raise ValueError("raw_tm and length are not broadcast-compatible") from exc
    if not np.isfinite(raw_values).all():
        raise ValueError("raw_tm must contain only finite values")
    if np.any(raw_values < 0.0) or np.any(raw_values > 1.0):
        raise ValueError("raw_tm must satisfy 0 <= raw_tm <= 1")
    if np.any(length_values < SHORT_MIN_LENGTH) or np.any(
        length_values > SHORT_MAX_LENGTH
    ):
        raise ValueError(
            f"length must satisfy {SHORT_MIN_LENGTH} <= length <= "
            f"{SHORT_MAX_LENGTH}"
        )

    scalar = raw_values.ndim == 0
    raw_flat = np.ascontiguousarray(raw_values.reshape(-1), dtype=np.float64)
    length_flat = np.asarray(length_values, dtype=np.int64).reshape(-1)
    mapped = np.empty(raw_flat.shape, dtype=np.float64)
    for resolved_length in np.unique(length_flat):
        selected = length_flat == resolved_length
        mapped[selected] = np.asarray(
            _native.map_short_scores(
                np.ascontiguousarray(raw_flat[selected]), int(resolved_length)
            ),
            dtype=np.float64,
        )
    result = mapped.reshape(raw_values.shape)
    return float(result) if scalar else result


__all__ = [
    "SHORT_MAX_LENGTH",
    "SHORT_MIN_LENGTH",
    "SHORT_SCORE_D0",
    "SHORT_SCORE_SCHEMA",
    "short_rigid_background",
    "short_score",
    "short_third_background",
    "standard_scale",
]
