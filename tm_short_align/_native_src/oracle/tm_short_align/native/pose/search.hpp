#pragma once

#include "../types.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

double search_fragment_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    int minimum_fragment_length,
    ScaleOrder scale_order,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
);

double search_full_seed(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
);

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
