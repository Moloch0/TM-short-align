#pragma once

#include "types.hpp"

#include <string>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {
struct TMSearchMoments;
}
}
namespace tm_short_align {
namespace native {

int available_threads();
int resolve_threads(int requested, py::ssize_t work_items);

std::uint64_t correspondence_code(
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int query_length,
    int target_length
);

bool correspondence_lex_less(
    std::uint32_t first_query_mask,
    std::uint32_t first_target_mask,
    std::uint32_t second_query_mask,
    std::uint32_t second_target_mask
);

void fixed_pose_tm_dp_batch(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose* poses,
    int pose_count,
    double alignment_d0,
    double gap_open,
    int min_matches,
    int max_matches,
    BatchedDPWorkspace& workspace,
    DPResult* results
);

void fixed_pose_tm_gapless_batch(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Pose* poses,
    int pose_count,
    double alignment_d0,
    int min_matches,
    int max_matches,
    BatchedDPWorkspace& workspace,
    DPResult* results
);

Pose fit_correspondence_pose(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length
);

PoseRefinementResult search_pose_for_correspondence(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    int minimum_fragment_length,
    ScaleOrder scale_order,
    CorrespondencePoseSolver correspondence_pose_solver,
    TMPoseWorkspace& workspace
);

PoseRefinementResult refine_correspondence_pose(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    const Pose& parent_pose,
    double d0,
    double normalization_length,
    TMPoseWorkspace& workspace,
    double* initial_score_out = nullptr
);

PoseRefinementResult evaluate_correspondence_pose(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    const Pose& pose,
    double d0,
    double normalization_length,
    TMPoseWorkspace& workspace
);

double calculate_correspondence_rmsd(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    const Pose& pose,
    TMPoseWorkspace& workspace
);

void configure_fit_bank(
    TMPoseWorkspace& workspace,
    bool requested
);

Pose fit_fragment_pose(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int target_start,
    int length,
    tm_score::detail::TMSearchMoments* shorter_moments = nullptr,
    int shortest = 0
);

Pose fit_endpoint_pose(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int query_length,
    int target_start,
    int target_length
);

void generate_spectral_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* query_centroids,
    const Scalar* target_centroids,
    const Scalar* query_axes,
    const Scalar* target_axes,
    const Scalar* query_descriptors,
    const Scalar* target_descriptors,
    const Scalar* query_weights,
    const Scalar* target_weights,
    const std::int16_t* query_starts,
    const std::int16_t* target_starts,
    const std::int16_t* query_lengths,
    const std::int16_t* target_lengths,
    int query_token_count,
    int target_token_count,
    int min_matches,
    const std::string& support_pair_mode,
    PoseInitMode pose_init,
    int seed_budget,
    bool use_band,
    std::vector<AlignmentSeed>& seeds
);

AlignmentOutput align_from_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    double alignment_d0,
    double gap_open,
    AlignmentMode alignment_mode,
    int min_matches,
    int max_matches,
    MinimumWindowPolicy minimum_window,
    ScaleOrder scale_order,
    CorrespondencePoseSolver correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    PairWorkspace& workspace
);

py::dict align_batch_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    double alignment_d0,
    int min_matches,
    int max_matches,
    const std::string& support_pair_mode,
    const std::string& pose_init,
    double gap_open,
    const std::string& minimum_window,
    const std::string& scale_order,
    const std::string& correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    int seed_budget,
    bool use_band,
    int num_threads,
    const std::string& alignment_mode
);

py::dict align_indexed_pairs_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>
        query_indices,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>
        target_indices,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    double alignment_d0,
    int min_matches,
    int max_matches,
    const std::string& support_pair_mode,
    const std::string& pose_init,
    double gap_open,
    const std::string& minimum_window,
    const std::string& scale_order,
    const std::string& correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    int seed_budget,
    bool use_band,
    int num_threads,
    const std::string& alignment_mode
);

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
