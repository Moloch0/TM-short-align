#include "kernel.hpp"

#include "batch/search_four.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {

namespace {

using namespace batch_detail;

void raw_tm_batch_same_length(
    const float* coords_a,
    const float* coords_b,
    std::size_t batch_size,
    int length,
    double d0,
    int minimum_fragment_length,
    int maximum_scale_count,
    TMScaleOrder scale_order,
    TMScaleStride scale_stride,
    double* output,
    int num_threads) {
    if (length < 0) throw std::invalid_argument("length must be non-negative");
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    if (!(d0 > 0.0) || !std::isfinite(d0)) {
        throw std::invalid_argument("d0 must be positive and finite");
    }
    if (minimum_fragment_length < 2) {
        throw std::invalid_argument("minimum_fragment_length must be at least 2");
    }
    if (batch_size == 0) return;
    if (coords_a == NULL || coords_b == NULL || output == NULL) {
        throw std::invalid_argument("coordinate and output pointers must be non-null");
    }
    if (length == 0) {
        std::fill(output, output + batch_size, 0.0);
        return;
    }

    const std::size_t pair_stride = static_cast<std::size_t>(length) * 3;
    const std::size_t blocks = (batch_size + 3) / 4;
    const BatchSearchContext context(
        length, d0, minimum_fragment_length, maximum_scale_count,
        scale_order);

    int threads = 1;
#ifdef _OPENMP
    const int maximum = omp_get_max_threads();
    threads = num_threads == 0
        ? std::min(maximum, 8)
        : std::min(num_threads, maximum);
    threads = std::max(1, std::min(threads, static_cast<int>(blocks)));
#endif

#pragma omp parallel num_threads(threads) if (blocks > 1)
    {
        PairWorkspace workspace[4];
        Batch4Workspace batch_workspace;
        BatchTransitionCache<BatchScoreTransition> transition_cache[4];
#pragma omp for schedule(dynamic, 1)
        for (std::int64_t block_index = 0;
             block_index < static_cast<std::int64_t>(blocks); ++block_index) {
            const std::size_t block = static_cast<std::size_t>(block_index);
            const std::size_t first = block * 4;
            const std::size_t count = std::min<std::size_t>(4, batch_size - first);
            if (count == 4) {
                score_batch4<false, BatchScoreTransition>(
                    batch_workspace, coords_a + first * pair_stride,
                    coords_b + first * pair_stride, pair_stride,
                    length, d0, context, transition_cache,
                    scale_stride, output + first);
                continue;
            }
            for (std::size_t lane = 0; lane < count; ++lane) {
                const std::size_t pair = first + lane;
                output[pair] = score_pair(
                    workspace[lane], coords_a + pair * pair_stride,
                    coords_b + pair * pair_stride, length, d0,
                    minimum_fragment_length, maximum_scale_count,
                    scale_order, scale_stride);
            }
        }
    }
}

void raw_tm_details_batch_same_length(
    const float* coords_a,
    const float* coords_b,
    std::size_t batch_size,
    int length,
    double d0,
    int minimum_fragment_length,
    int maximum_scale_count,
    TMScaleOrder scale_order,
    TMScaleStride scale_stride,
    const TMScoreDetailBuffers& output,
    int num_threads) {
    if (length < 0) throw std::invalid_argument("length must be non-negative");
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    if (!(d0 > 0.0) || !std::isfinite(d0)) {
        throw std::invalid_argument("d0 must be positive and finite");
    }
    if (minimum_fragment_length < 2) {
        throw std::invalid_argument("minimum_fragment_length must be at least 2");
    }
    if (batch_size == 0) return;
    if (coords_a == NULL || coords_b == NULL || output.scores == NULL ||
        output.effective_counts == NULL || output.top3_sums == NULL ||
        output.remainder_sums == NULL || output.participation_ratios == NULL ||
        output.top3_fractions == NULL || output.distances == NULL ||
        output.weights == NULL || output.rotations == NULL ||
        output.translations == NULL || output.winning_seed_lengths == NULL ||
        output.winning_seed_starts == NULL ||
        output.winning_seed_ends == NULL ||
        output.winning_refinement_iterations == NULL ||
        output.winning_support_sizes == NULL || output.seed_counts == NULL ||
        output.transition_evaluations == NULL ||
        output.cross_seed_cache_hits == NULL ||
        output.same_seed_cycle_hits == NULL) {
        throw std::invalid_argument("TM-score detailed output pointers must be non-null");
    }

    if (length == 0) {
        for (std::size_t pair = 0; pair < batch_size; ++pair) {
            output.scores[pair] = 0.0;
            output.effective_counts[pair] = 0.0;
            output.top3_sums[pair] = 0.0;
            output.remainder_sums[pair] = 0.0;
            output.participation_ratios[pair] = 0.0;
            output.top3_fractions[pair] = 0.0;
            output.winning_seed_lengths[pair] = -1;
            output.winning_seed_starts[pair] = -1;
            output.winning_seed_ends[pair] = -1;
            output.winning_refinement_iterations[pair] = -1;
            output.winning_support_sizes[pair] = 0;
            output.seed_counts[pair] = 0;
            output.transition_evaluations[pair] = 0;
            output.cross_seed_cache_hits[pair] = 0;
            output.same_seed_cycle_hits[pair] = 0;
            const std::size_t rotation_offset = pair * 9;
            const std::size_t translation_offset = pair * 3;
            for (int row = 0; row < 3; ++row) {
                output.translations[translation_offset + row] = 0.0;
                for (int column = 0; column < 3; ++column) {
                    output.rotations[rotation_offset + row * 3 + column] =
                        row == column ? 1.0 : 0.0;
                }
            }
        }
        return;
    }

    const std::size_t pair_stride = static_cast<std::size_t>(length) * 3;
    const std::size_t simd_pairs = batch_size - batch_size % 4;
    const std::size_t blocks = simd_pairs / 4;
    const BatchSearchContext context(
        length, d0, minimum_fragment_length, maximum_scale_count,
        scale_order);
    int threads = 1;
#ifdef _OPENMP
    const int maximum = omp_get_max_threads();
    threads = num_threads == 0
        ? std::min(maximum, 8)
        : std::min(num_threads, maximum);
    threads = std::max(
        1,
        std::min(threads, static_cast<int>(std::max<std::size_t>(1, blocks))));
#endif

#pragma omp parallel num_threads(threads) if (blocks > 1)
    {
        Batch4Workspace batch_workspace;
        BatchTransitionCache<TMSearchTransition> transition_cache[4];
#pragma omp for schedule(dynamic, 1)
        for (std::int64_t block_index = 0;
             block_index < static_cast<std::int64_t>(blocks); ++block_index) {
            const std::size_t first = static_cast<std::size_t>(block_index) * 4;
            score_batch4<true, TMSearchTransition>(
                batch_workspace, coords_a + first * pair_stride,
                coords_b + first * pair_stride, pair_stride,
                length, d0, context, transition_cache,
                scale_stride, output.scores + first,
                first, &output);
        }
    }

    PairWorkspace workspace;
    for (std::size_t pair = simd_pairs; pair < batch_size; ++pair) {
        score_pair_detailed(
            workspace, coords_a + pair * pair_stride,
            coords_b + pair * pair_stride, pair, length, d0,
            minimum_fragment_length, maximum_scale_count,
            scale_order, scale_stride, output);
    }
}

}  // namespace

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
    int num_threads) {
    const TMScoreSettings settings = resolve_tm_score_settings(
        length, mode, minimum_fragment_length);
    raw_tm_batch_same_length(
        coords_a, coords_b, batch_size, length, settings.d0,
        settings.minimum_fragment_length, settings.maximum_scale_count,
        scale_order, scale_stride, output, num_threads);
    if (mode == TMScoreMode::Short) {
        for (std::size_t pair = 0; pair < batch_size; ++pair) {
            output[pair] = short_score(output[pair], length);
        }
    }
}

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
    int num_threads) {
    if (output.scores == NULL || output.raw_tm == NULL ||
        output.third_point_backgrounds == NULL ||
        output.rigid_backgrounds == NULL || output.d0_values == NULL) {
        throw std::invalid_argument(
            "TM-score semantic output pointers must be non-null");
    }
    const TMScoreSettings settings = resolve_tm_score_settings(
        length, mode, minimum_fragment_length);
    TMScoreDetailBuffers raw_output = output;
    raw_output.scores = output.raw_tm;
    raw_tm_details_batch_same_length(
        coords_a, coords_b, batch_size, length, settings.d0,
        settings.minimum_fragment_length, settings.maximum_scale_count,
        scale_order, scale_stride, raw_output, num_threads);

    const double third_background = mode == TMScoreMode::Short
        ? short_third_background(length)
        : 0.0;
    const double rigid_background = mode == TMScoreMode::Short
        ? kShortTwoPointBackground + third_background
        : 0.0;
    for (std::size_t pair = 0; pair < batch_size; ++pair) {
        const double raw_tm = output.raw_tm[pair];
        output.scores[pair] = mode == TMScoreMode::Short
            ? short_score(raw_tm, length)
            : raw_tm;
        output.third_point_backgrounds[pair] = third_background;
        output.rigid_backgrounds[pair] = rigid_background;
        output.d0_values[pair] = settings.d0;
    }
}

}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
