#pragma once

#include <cstddef>
#include <cstdint>

#include "score_mode.hpp"
#include "search_options.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {

// Compute the complete fixed-correspondence TM metric for a homogeneous batch.
// Coordinates are contiguous row-major arrays with shape [batch, length, 3].
// Classic mode returns raw TM-score. Short mode owns its fixed search
// parameters and returns the background-corrected final TM-short score.
void tm_score_batch_same_length(
    const float* coords_a,
    const float* coords_b,
    std::size_t batch_size,
    int length,
    TMScoreMode mode,
    int minimum_fragment_length,
    TMScaleOrder scale_order,
    TMScaleStride scale_stride,
    double* output,
    int num_threads);

struct TMScoreDetailBuffers {
    double* scores;
    double* raw_tm;
    double* third_point_backgrounds;
    double* rigid_backgrounds;
    double* d0_values;
    double* effective_counts;
    double* top3_sums;
    double* remainder_sums;
    double* participation_ratios;
    double* top3_fractions;
    double* distances;
    double* weights;
    double* rotations;
    double* translations;
    std::int32_t* winning_seed_lengths;
    std::int32_t* winning_seed_starts;
    std::int32_t* winning_seed_ends;
    std::int32_t* winning_refinement_iterations;
    std::int32_t* winning_support_sizes;
    std::int32_t* seed_counts;
    std::int32_t* transition_evaluations;
    std::int32_t* cross_seed_cache_hits;
    std::int32_t* same_seed_cycle_hits;
};

// Detailed analysis path. Per-residue arrays are row-major with shape
// [batch, length]; rotations and translations have shapes [batch, 3, 3] and
// [batch, 3].
void tm_score_details_batch_same_length(
    const float* coords_a,
    const float* coords_b,
    std::size_t batch_size,
    int length,
    TMScoreMode mode,
    int minimum_fragment_length,
    TMScaleOrder scale_order,
    TMScaleStride scale_stride,
    const TMScoreDetailBuffers& output,
    int num_threads);

}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
