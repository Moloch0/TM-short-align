#pragma once

#include "../types.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

inline void rank_subset_masks(
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    std::uint32_t rank_mask,
    std::uint32_t& subset_query_mask,
    std::uint32_t& subset_target_mask
) {
    subset_query_mask = 0U;
    subset_target_mask = 0U;
    int rank = 0;
    for (int index = 0; index < 32; ++index) {
        if ((query_mask & (std::uint32_t{1} << index)) == 0U) continue;
        if ((rank_mask & (std::uint32_t{1} << rank)) != 0U) {
            subset_query_mask |= std::uint32_t{1} << index;
        }
        ++rank;
    }
    rank = 0;
    for (int index = 0; index < 32; ++index) {
        if ((target_mask & (std::uint32_t{1} << index)) == 0U) continue;
        if ((rank_mask & (std::uint32_t{1} << rank)) != 0U) {
            subset_target_mask |= std::uint32_t{1} << index;
        }
        ++rank;
    }
}

inline void tm_matrix_to_row_pose(
    const double translation[3],
    const double rotation[3][3],
    Pose& pose
) {
    for (int axis = 0; axis < 3; ++axis) {
        pose.translation[axis] = translation[axis];
        for (int source_axis = 0; source_axis < 3; ++source_axis) {
            pose.rotation[source_axis * 3 + axis] =
                rotation[axis][source_axis];
        }
    }
}

inline void prepare_correspondence_indices(
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    TMPoseWorkspace& workspace
) {
    if (
        matched_length <= 0
        || matched_length > std::min(query_length, target_length)
    ) {
        throw std::invalid_argument("invalid correspondence length");
    }
    workspace.query_indices.clear();
    workspace.target_indices.clear();
    workspace.query_indices.reserve(matched_length);
    workspace.target_indices.reserve(matched_length);
    for (int index = 0; index < query_length; ++index) {
        if (query_mask & (std::uint32_t{1} << index)) {
            workspace.query_indices.push_back(index);
        }
    }
    for (int index = 0; index < target_length; ++index) {
        if (target_mask & (std::uint32_t{1} << index)) {
            workspace.target_indices.push_back(index);
        }
    }
    if (
        static_cast<int>(workspace.query_indices.size()) != matched_length
        || static_cast<int>(workspace.target_indices.size()) != matched_length
    ) {
        throw std::invalid_argument(
            "correspondence masks disagree with matched_length"
        );
    }
}

inline double squared_residual(
    const Scalar* x,
    const Scalar* y,
    const Pose& pose
) {
    double distance2 = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double aligned = x[0] * pose.rotation[axis]
            + x[1] * pose.rotation[3 + axis]
            + x[2] * pose.rotation[6 + axis]
            + pose.translation[axis];
        const double residual = aligned - y[axis];
        distance2 += residual * residual;
    }
    return distance2;
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
