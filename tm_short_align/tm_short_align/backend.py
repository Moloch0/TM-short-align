from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..dtypes import (
    COORD_DTYPE,
    DTYPE_CONTRACT_VERSION,
    RESULT_DTYPE,
    dtype_name,
)
from ..tm_score.core import SHORT_MAX_LENGTH, SHORT_MIN_LENGTH
from .models import (
    AlignmentConfig,
    MinimumWindow,
    ScaleOrder,
)

try:
    from . import _native as _NATIVE
except ImportError as exc:
    raise ImportError(
        "TM-short alignment requires its C++ extension; rebuild the package"
    ) from exc
if getattr(_NATIVE, "TM_SHORT_ALIGN_API_VERSION", None) != 31:
    raise ImportError(
        "TM-short alignment C++ extension is incompatible; rebuild the package"
    )
native_coordinate_contract = (
    int(getattr(_NATIVE, "DTYPE_CONTRACT_VERSION", -1)),
    str(getattr(_NATIVE, "COORD_DTYPE_NAME", "")),
    int(getattr(_NATIVE, "COORD_DTYPE_ITEMSIZE", -1)),
)
python_coordinate_contract = (
    DTYPE_CONTRACT_VERSION,
    dtype_name(COORD_DTYPE),
    COORD_DTYPE.itemsize,
)
if native_coordinate_contract != python_coordinate_contract:
    raise ImportError(
        "TM-short alignment extension has a stale coordinate dtype contract: "
        f"native={native_coordinate_contract}, "
        f"python={python_coordinate_contract}; rebuild the extension"
    )
native_result_contract = (
    str(getattr(_NATIVE, "RESULT_DTYPE_NAME", "")),
    int(getattr(_NATIVE, "RESULT_DTYPE_ITEMSIZE", -1)),
)
python_result_contract = (
    dtype_name(RESULT_DTYPE),
    RESULT_DTYPE.itemsize,
)
if native_result_contract != python_result_contract:
    raise ImportError(
        "TM-short alignment extension has a stale result dtype contract: "
        f"native={native_result_contract}, python={python_result_contract}; "
        "rebuild the extension"
    )


def _coordinates(value: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{name} must contain real numbers")
    coordinates = np.asarray(raw, dtype=np.float32, order="C")
    if coordinates.ndim != 3 or coordinates.shape[2] != 3:
        raise ValueError(
            f"{name} must have shape (batch, length, 3), got "
            f"{coordinates.shape}"
        )
    if coordinates.shape[0] <= 0 or coordinates.shape[1] <= 0:
        raise ValueError(f"{name} must not be empty")
    if coordinates.shape[1] > 32:
        raise ValueError("TM-short alignment currently supports chain lengths <= 32")
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    return np.ascontiguousarray(coordinates)


def max_threads() -> int:
    """Return the OpenMP thread capacity visible to the alignment backend."""

    return max(1, int(_NATIVE.max_threads()))


def _match_limits(
    query_length: int,
    target_length: int,
    config: AlignmentConfig,
) -> tuple[int, int]:
    available = min(query_length, target_length)
    maximum = min(available, SHORT_MAX_LENGTH)
    minimum = max(
        SHORT_MIN_LENGTH,
        config.min_matches,
        config.coverage.minimum_matches(query_length, target_length),
    )
    if minimum > maximum:
        raise ValueError(
            "no legal TM-short correspondence: "
            f"effective min_matches={minimum}, maximum={maximum}"
        )
    return minimum, maximum


def _minimum_window_name(value: MinimumWindow) -> str:
    return str(value)


def _resolve_minimum_window(length: int, policy: MinimumWindow) -> int:
    if policy == 2:
        return min(length, 2)
    if policy == 3:
        return min(length, 3)
    if policy == "2-half":
        minimum = 2 if length <= 11 and length % 2 == 1 else 3
        return min(length, minimum)
    raise ValueError("minimum_window must be 2, 3, or '2-half'")


def _default_seed_scales(
    available: int,
    minimum_window: int,
    scale_order: ScaleOrder,
) -> np.ndarray:
    minimum = min(available, max(2, minimum_window))
    if scale_order == "coarse_to_fine":
        values: list[int] = []
        current = available
        while current > minimum:
            values.append(current)
            current = max(minimum, current // 2)
        values.append(minimum)
        return np.asarray(values, dtype=np.int16)
    if scale_order == "fine_to_coarse":
        values = [minimum]
        current = minimum
        while current < available:
            current = available if current > available // 2 else current * 2
            values.append(current)
        return np.asarray(values, dtype=np.int16)
    raise ValueError("invalid scale_order")


def _resolve_seed_scales(
    length: int,
    minimum_window: int,
    scale_order: ScaleOrder,
    scales: tuple[int, ...] | np.ndarray | None,
) -> np.ndarray:
    if scales is None:
        return _default_seed_scales(length, minimum_window, scale_order)
    resolved = np.asarray(scales, dtype=np.int16)
    if resolved.ndim != 1 or resolved.size == 0:
        raise ValueError("scales must be a nonempty 1D sequence")
    if np.any(resolved < minimum_window) or np.any(resolved > length):
        raise ValueError(
            "scales must satisfy minimum_window <= scale <= length"
        )
    ordered = list(dict.fromkeys(int(value) for value in resolved))
    return np.ascontiguousarray(np.asarray(ordered, dtype=np.int16))


def _multiscale_bank(
    coordinates: np.ndarray,
    scales: np.ndarray,
    stride_fraction: float,
    num_threads: int,
) -> dict[str, Any]:
    return _NATIVE.build_regular_spectral_token_bank_scales(
        coordinates,
        scales,
        stride_fraction=stride_fraction,
        num_threads=num_threads,
    )


def build_seed_bank(
    coordinates: np.ndarray,
    *,
    minimum_window: MinimumWindow = "2-half",
    scale_order: ScaleOrder = "coarse_to_fine",
    scales: tuple[int, ...] | np.ndarray | None = None,
    stride_fraction: float = 0.5,
    num_threads: int = 0,
) -> dict[str, Any]:
    """Build one reusable regular multiscale SeedBank per structure."""

    values = _coordinates(coordinates, "coordinates")
    if minimum_window not in (2, 3, "2-half"):
        raise ValueError("minimum_window must be 2, 3, or '2-half'")
    if scale_order not in ("coarse_to_fine", "fine_to_coarse"):
        raise ValueError(
            "scale_order must be 'coarse_to_fine' or 'fine_to_coarse'"
        )
    resolved_minimum_window = _resolve_minimum_window(
        int(values.shape[1]), minimum_window
    )
    stride_fraction = float(stride_fraction)
    if not math.isfinite(stride_fraction) or not 0.0 < stride_fraction <= 1.0:
        raise ValueError("stride_fraction must satisfy 0 < value <= 1")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int):
        raise TypeError("num_threads must be an integer")
    if num_threads < 0:
        raise ValueError("num_threads must be nonnegative")
    resolved_scales = _resolve_seed_scales(
        int(values.shape[1]),
        resolved_minimum_window,
        scale_order,
        scales,
    )
    bank = dict(_multiscale_bank(
        values,
        resolved_scales,
        stride_fraction,
        num_threads,
    ))
    bank["scales"] = resolved_scales
    bank["node_count"] = int(values.shape[0])
    bank["chain_length"] = int(values.shape[1])
    bank["minimum_window"] = _minimum_window_name(minimum_window)
    bank["resolved_minimum_window"] = resolved_minimum_window
    bank["scale_order"] = scale_order
    bank["stride_fraction"] = stride_fraction
    return bank


def _bank_array(
    bank: dict[str, Any],
    name: str,
    dtype: np.dtype,
    dimensions: tuple[int, ...],
) -> np.ndarray:
    try:
        array = np.asarray(bank[name], dtype=dtype, order="C")
    except KeyError as exc:
        raise ValueError(f"SeedBank is missing {name!r}") from exc
    if array.ndim not in dimensions:
        raise ValueError(f"SeedBank {name!r} has invalid shape")
    return np.ascontiguousarray(array)


def _validate_seed_bank(
    bank: dict[str, Any],
    *,
    node_count: int,
    chain_length: int,
    config: AlignmentConfig,
    name: str,
) -> None:
    if int(bank.get("node_count", node_count)) != node_count:
        raise ValueError(f"{name} node count does not match coordinates")
    if int(bank.get("chain_length", chain_length)) != chain_length:
        raise ValueError(f"{name} chain length does not match coordinates")
    expected_window = _resolve_minimum_window(
        chain_length, config.minimum_window
    )
    if int(bank.get("resolved_minimum_window", expected_window)) != expected_window:
        raise ValueError(f"{name} minimum window does not match config")
    if bank.get("scale_order", config.scale_order) != config.scale_order:
        raise ValueError(f"{name} scale order does not match config")
    if not math.isclose(
        float(bank.get("stride_fraction", config.stride_fraction)),
        config.stride_fraction,
    ):
        raise ValueError(f"{name} stride fraction does not match config")


def _align_with_seed_banks(
    query: np.ndarray,
    target: np.ndarray,
    query_bank: dict[str, Any],
    target_bank: dict[str, Any],
    query_indices: np.ndarray,
    target_indices: np.ndarray,
    config: AlignmentConfig,
    min_matches: int,
    max_matches: int,
    alignment_d0: float,
) -> dict[str, Any]:
    return _NATIVE.align_indexed_pairs(
        query,
        target,
        np.ascontiguousarray(query_indices, dtype=np.int64),
        np.ascontiguousarray(target_indices, dtype=np.int64),
        _bank_array(query_bank, "centroids", np.dtype(np.float32), (3,)),
        _bank_array(target_bank, "centroids", np.dtype(np.float32), (3,)),
        _bank_array(query_bank, "axes", np.dtype(np.float32), (4,)),
        _bank_array(target_bank, "axes", np.dtype(np.float32), (4,)),
        _bank_array(query_bank, "descriptors", np.dtype(np.float32), (3,)),
        _bank_array(target_bank, "descriptors", np.dtype(np.float32), (3,)),
        _bank_array(query_bank, "weights", np.dtype(np.float32), (1, 2)),
        _bank_array(target_bank, "weights", np.dtype(np.float32), (1, 2)),
        _bank_array(query_bank, "starts", np.dtype(np.int16), (1, 2)),
        _bank_array(target_bank, "starts", np.dtype(np.int16), (1, 2)),
        _bank_array(query_bank, "lengths", np.dtype(np.int16), (1, 2)),
        _bank_array(target_bank, "lengths", np.dtype(np.int16), (1, 2)),
        alignment_d0=alignment_d0,
        min_matches=min_matches,
        max_matches=max_matches,
        support_pair_mode=config.support_pair_mode,
        pose_init=config.pose_init,
        gap_open=config.gap_open,
        alignment_mode=config.alignment_mode,
        minimum_window=_minimum_window_name(config.minimum_window),
        scale_order=config.scale_order,
        correspondence_pose_solver=config.correspondence_pose_solver,
        initial_support_cutoff=config.initial_support_cutoff,
        refinement_support_cutoff=config.refinement_support_cutoff,
        refinement_iterations=config.refinement_iterations,
        seed_budget=config.seed_budget,
        use_band=config.use_band,
        num_threads=config.num_threads,
    )


def _finalize_batch_output(
    output: dict[str, Any],
) -> dict[str, Any]:
    failed = np.flatnonzero(np.asarray(output["status"]) != 0)
    if failed.size:
        indices = ", ".join(str(int(index)) for index in failed[:8])
        suffix = "..." if failed.size > 8 else ""
        raise RuntimeError(
            f"TM-short alignment failed for batch indices {indices}{suffix}"
        )
    return {
        "tm_short": output["tm_short"],
        "raw_tm": output["raw_tm"],
        "rmsd": output["rmsd"],
        "query_mask": output["query_mask"],
        "target_mask": output["target_mask"],
        "matched_length": output["matched_length"],
        "rotation": output["rotation"],
        "translation": output["translation"],
        "distances": output["distances"],
    }


def align_batch(
    coords_query_batch: np.ndarray,
    coords_target_batch: np.ndarray,
    *,
    config: AlignmentConfig | None = None,
) -> dict[str, Any]:
    """Align equal-sized batches with coverage-constrained TM-short alignment.

    Each pair is single-threaded; OpenMP parallelism is across batch pairs.
    The fixed-pose DP uses the configured TM kernel scale (default ``0.5``),
    and final candidates use production rigid-background correction.
    """

    cfg = AlignmentConfig() if config is None else config
    if not isinstance(cfg, AlignmentConfig):
        raise TypeError("config must be an AlignmentConfig")
    query = _coordinates(coords_query_batch, "coords_query_batch")
    target = _coordinates(coords_target_batch, "coords_target_batch")
    if query.shape[0] != target.shape[0]:
        raise ValueError("query and target batches must have the same size")
    query_length = int(query.shape[1])
    target_length = int(target.shape[1])
    min_matches, max_matches = _match_limits(
        query_length,
        target_length,
        cfg,
    )
    alignment_d0 = cfg.alignment_d0
    query_bank = build_seed_bank(
        query,
        minimum_window=cfg.minimum_window,
        scale_order=cfg.scale_order,
        stride_fraction=cfg.stride_fraction,
        num_threads=cfg.num_threads,
    )
    target_bank = build_seed_bank(
        target,
        minimum_window=cfg.minimum_window,
        scale_order=cfg.scale_order,
        stride_fraction=cfg.stride_fraction,
        num_threads=cfg.num_threads,
    )
    indices = np.arange(query.shape[0], dtype=np.intp)
    output = _align_with_seed_banks(
        query,
        target,
        query_bank,
        target_bank,
        indices,
        indices,
        cfg,
        min_matches,
        max_matches,
        alignment_d0,
    )
    return _finalize_batch_output(output)


def align_indexed_pairs(
    query_coordinates: np.ndarray,
    target_coordinates: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    *,
    config: AlignmentConfig | None = None,
    query_seed_bank: dict[str, Any] | None = None,
    target_seed_bank: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Align indexed node pairs with reusable per-node SeedBanks."""

    cfg = AlignmentConfig() if config is None else config
    if not isinstance(cfg, AlignmentConfig):
        raise TypeError("config must be an AlignmentConfig")
    query_values = _coordinates(query_coordinates, "query_coordinates")
    target_values = _coordinates(target_coordinates, "target_coordinates")
    source = np.asarray(source_indices, dtype=np.intp)
    target = np.asarray(target_indices, dtype=np.intp)
    if source.ndim != 1 or target.ndim != 1 or source.shape != target.shape:
        raise ValueError("source_indices and target_indices must be equal 1D arrays")
    if source.size == 0:
        raise ValueError("pair index arrays must not be empty")
    if int(source.min()) < 0 or int(target.min()) < 0:
        raise ValueError("pair indices must be non-negative")
    if (
        int(source.max()) >= query_values.shape[0]
        or int(target.max()) >= target_values.shape[0]
    ):
        raise ValueError("pair index exceeds the coordinate array")
    query_length = int(query_values.shape[1])
    target_length = int(target_values.shape[1])
    min_matches, max_matches = _match_limits(
        query_length, target_length, cfg
    )
    alignment_d0 = cfg.alignment_d0
    if query_seed_bank is None:
        query_seed_bank = build_seed_bank(
            query_values,
            minimum_window=cfg.minimum_window,
            scale_order=cfg.scale_order,
            stride_fraction=cfg.stride_fraction,
            num_threads=cfg.num_threads,
        )
    else:
        _validate_seed_bank(
            query_seed_bank,
            node_count=int(query_values.shape[0]),
            chain_length=query_length,
            config=cfg,
            name="query_seed_bank",
        )
    if target_seed_bank is None:
        target_seed_bank = build_seed_bank(
            target_values,
            minimum_window=cfg.minimum_window,
            scale_order=cfg.scale_order,
            stride_fraction=cfg.stride_fraction,
            num_threads=cfg.num_threads,
        )
    else:
        _validate_seed_bank(
            target_seed_bank,
            node_count=int(target_values.shape[0]),
            chain_length=target_length,
            config=cfg,
            name="target_seed_bank",
        )
    output = _align_with_seed_banks(
        query_values,
        target_values,
        query_seed_bank,
        target_seed_bank,
        source,
        target,
        cfg,
        min_matches,
        max_matches,
        alignment_d0,
    )
    return _finalize_batch_output(output)


__all__ = [
    "align_batch",
    "align_indexed_pairs",
    "build_seed_bank",
    "max_threads",
]
