from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from ..coverage import Coverage, CoverageLike
from ..tm_score.core import SHORT_MAX_LENGTH, SHORT_MIN_LENGTH


MinimumWindow = Literal[2, 3, "2-half"]
PoseInit = Literal["pca", "kabsch"]
ScaleOrder = Literal["coarse_to_fine", "fine_to_coarse"]
CorrespondencePoseSolver = Literal["full_refine", "fragment_search"]
AlignmentMode = Literal["ordered", "gapless"]
SupportPairMode = Literal[
    "equal_length",
    "cross_length",
    "all_lengths",
]


@dataclass(frozen=True, slots=True)
class AlignmentConfig:
    """Configuration for approximate ordered or gapless TM-short alignment."""

    coverage: CoverageLike = 0.8
    min_matches: int = 3
    gap_open: float = 0.0
    alignment_d0: float = 0.5
    minimum_window: MinimumWindow = "2-half"
    scale_order: ScaleOrder = "coarse_to_fine"
    correspondence_pose_solver: CorrespondencePoseSolver = "full_refine"
    pose_init: PoseInit = "pca"
    initial_support_cutoff: float = 0.5
    refinement_support_cutoff: float = 0.75
    refinement_iterations: int = 30
    num_threads: int = 0
    stride_fraction: float = 0.5
    seed_budget: int = 0
    support_pair_mode: SupportPairMode = "equal_length"
    use_band: bool = True
    alignment_mode: AlignmentMode = "ordered"

    def __post_init__(self) -> None:
        if self.alignment_mode not in ("ordered", "gapless"):
            raise ValueError(
                "alignment_mode must be 'ordered' or 'gapless'"
            )
        if self.support_pair_mode not in (
            "equal_length",
            "cross_length",
            "all_lengths",
        ):
            raise ValueError("invalid support_pair_mode")
        if self.use_band and self.support_pair_mode != "equal_length":
            raise ValueError(
                "use_band requires support_pair_mode='equal_length'"
            )
        if self.minimum_window not in (2, 3, "2-half"):
            raise ValueError("minimum_window must be 2, 3, or '2-half'")
        if self.scale_order not in ("coarse_to_fine", "fine_to_coarse"):
            raise ValueError(
                "scale_order must be 'coarse_to_fine' or 'fine_to_coarse'"
            )
        if self.correspondence_pose_solver not in (
            "full_refine",
            "fragment_search",
        ):
            raise ValueError(
                "correspondence_pose_solver must be 'full_refine' or "
                "'fragment_search'"
            )
        if self.pose_init not in ("pca", "kabsch"):
            raise ValueError("pose_init must be 'pca' or 'kabsch'")
        if self.pose_init == "kabsch" and self.support_pair_mode != "equal_length":
            raise ValueError(
                "pose_init='kabsch' requires support_pair_mode='equal_length'"
            )
        object.__setattr__(self, "coverage", Coverage.parse(self.coverage))
        if isinstance(self.min_matches, bool) or not isinstance(
            self.min_matches, int
        ):
            raise TypeError("min_matches must be an integer")
        if not SHORT_MIN_LENGTH <= self.min_matches <= SHORT_MAX_LENGTH:
            raise ValueError(
                f"min_matches must satisfy {SHORT_MIN_LENGTH} <= value <= "
                f"{SHORT_MAX_LENGTH}"
            )
        gap_open = float(self.gap_open)
        if not math.isfinite(gap_open) or gap_open > 0.0:
            raise ValueError("gap_open must be finite and non-positive")
        if self.alignment_mode == "gapless" and gap_open != 0.0:
            raise ValueError(
                "gap_open must be zero when alignment_mode='gapless'"
            )
        object.__setattr__(self, "gap_open", gap_open)
        alignment_d0 = float(self.alignment_d0)
        if not math.isfinite(alignment_d0) or alignment_d0 <= 0.0:
            raise ValueError("alignment_d0 must be positive and finite")
        object.__setattr__(self, "alignment_d0", alignment_d0)
        for name in ("initial_support_cutoff", "refinement_support_cutoff"):
            cutoff = float(getattr(self, name))
            if not math.isfinite(cutoff) or cutoff <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, cutoff)
        for name in ("refinement_iterations", "num_threads", "seed_budget"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        stride = float(self.stride_fraction)
        if not math.isfinite(stride) or not 0.0 < stride <= 1.0:
            raise ValueError("stride_fraction must satisfy 0 < value <= 1")
        object.__setattr__(self, "stride_fraction", stride)

__all__ = [
    "AlignmentConfig",
    "AlignmentMode",
    "MinimumWindow",
    "PoseInit",
    "ScaleOrder",
    "CorrespondencePoseSolver",
    "SupportPairMode",
]
