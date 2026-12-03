#pragma once

#include "../kernel.hpp"
#include "../core_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace batch_detail {

using namespace detail;

struct PairWorkspace {
    std::vector<double> coordinates;
    std::vector<double*> rows_a;
    std::vector<double*> rows_b;

    void load(const float* a, const float* b, int length) {
        coordinates.resize(static_cast<std::size_t>(length) * 6);
        rows_a.resize(length);
        rows_b.resize(length);
        double* a_storage = coordinates.data();
        double* b_storage = a_storage + static_cast<std::size_t>(length) * 3;
        for (int residue = 0; residue < length; ++residue) {
            rows_a[residue] = a_storage + static_cast<std::size_t>(residue) * 3;
            rows_b[residue] = b_storage + static_cast<std::size_t>(residue) * 3;
            for (int axis = 0; axis < 3; ++axis) {
                const std::size_t offset = static_cast<std::size_t>(residue) * 3 + axis;
                rows_a[residue][axis] = static_cast<double>(a[offset]);
                rows_b[residue][axis] = static_cast<double>(b[offset]);
            }
        }
    }
};

double score_pair(PairWorkspace& workspace, const float* a, const float* b,
                  int length, double d0, int minimum_fragment_length,
                  int maximum_scale_count, TMScaleOrder scale_order,
                  TMScaleStride scale_stride) {
    if (length == 0) return 0.0;
    workspace.load(a, b, length);

    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    double rms = 0.0;
    const double local_d0_search = std::max(4.5, std::min(8.0, d0));
    const double score_d8 = 1.5 * std::pow(static_cast<double>(length), 0.3) + 3.5;
    return TMscore8_search_moments(
        workspace.rows_a.data(), workspace.rows_b.data(), length,
        translation, rotation, 1, 0, &rms, local_d0_search,
        static_cast<double>(length), score_d8, d0, minimum_fragment_length,
        NULL, NULL, false, NULL, scale_order, scale_stride,
        maximum_scale_count);
}

inline void update_top3(double value, double top3[3]) {
    if (value <= top3[2]) return;
    if (value > top3[0]) {
        top3[2] = top3[1];
        top3[1] = top3[0];
        top3[0] = value;
    } else if (value > top3[1]) {
        top3[2] = top3[1];
        top3[1] = value;
    } else {
        top3[2] = value;
    }
}

inline void score_pair_detailed(PairWorkspace& workspace, const float* a,
                         const float* b, std::size_t pair, int length,
                         double d0, int minimum_fragment_length,
                         int maximum_scale_count,
                         TMScaleOrder scale_order,
                         TMScaleStride scale_stride,
                         const TMScoreDetailBuffers& output) {
    workspace.load(a, b, length);

    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    double rms = 0.0;
    TMSearchDiagnostics diagnostics;
    const double local_d0_search = std::max(4.5, std::min(8.0, d0));
    const double score_d8 =
        1.5 * std::pow(static_cast<double>(length), 0.3) + 3.5;
    const double score = TMscore8_search_moments(
        workspace.rows_a.data(), workspace.rows_b.data(), length,
        translation, rotation, 1, 0, &rms, local_d0_search,
        static_cast<double>(length), score_d8, d0, minimum_fragment_length,
        NULL, NULL, false, &diagnostics, scale_order, scale_stride,
        maximum_scale_count);

    double effective_count = 0.0;
    double squared_weight_sum = 0.0;
    double top3[3] = {0.0, 0.0, 0.0};
    const double inv_d02 = 1.0 / (d0 * d0);
    const std::size_t residue_offset = pair * static_cast<std::size_t>(length);
    for (int residue = 0; residue < length; ++residue) {
        const double* x = workspace.rows_a[residue];
        const double* y = workspace.rows_b[residue];
        const double dx = translation[0] + rotation[0][0] * x[0] +
            rotation[0][1] * x[1] + rotation[0][2] * x[2] - y[0];
        const double dy = translation[1] + rotation[1][0] * x[0] +
            rotation[1][1] * x[1] + rotation[1][2] * x[2] - y[1];
        const double dz = translation[2] + rotation[2][0] * x[0] +
            rotation[2][1] * x[1] + rotation[2][2] * x[2] - y[2];
        const double distance2 = dx * dx + dy * dy + dz * dz;
        const double weight = 1.0 / (1.0 + distance2 * inv_d02);
        const std::size_t index = residue_offset + static_cast<std::size_t>(residue);
        output.distances[index] = std::sqrt(distance2);
        output.weights[index] = weight;
        effective_count += weight;
        squared_weight_sum += weight * weight;
        update_top3(weight, top3);
    }

    const double top3_sum = top3[0] + top3[1] + top3[2];
    output.scores[pair] = score;
    output.effective_counts[pair] = effective_count;
    output.top3_sums[pair] = top3_sum;
    output.remainder_sums[pair] = effective_count - top3_sum;
    output.participation_ratios[pair] = (
        squared_weight_sum > 0.0
            ? effective_count * effective_count / squared_weight_sum
            : 0.0);
    output.top3_fractions[pair] =
        effective_count > 0.0 ? top3_sum / effective_count : 0.0;

    const std::size_t rotation_offset = pair * 9;
    const std::size_t translation_offset = pair * 3;
    for (int row = 0; row < 3; ++row) {
        output.translations[translation_offset + row] =
            translation[row];
        for (int column = 0; column < 3; ++column) {
            output.rotations[rotation_offset + row * 3 + column] =
                rotation[column][row];
        }
    }
    output.winning_seed_lengths[pair] = diagnostics.winning_seed_length;
    output.winning_seed_starts[pair] = diagnostics.winning_seed_start;
    output.winning_seed_ends[pair] = diagnostics.winning_seed_end;
    output.winning_refinement_iterations[pair] =
        diagnostics.winning_refinement_iteration;
    output.winning_support_sizes[pair] = diagnostics.winning_support_size;
    output.seed_counts[pair] = diagnostics.seed_count;
    output.transition_evaluations[pair] = diagnostics.transition_evaluations;
    output.cross_seed_cache_hits[pair] = diagnostics.cross_seed_cache_hits;
    output.same_seed_cycle_hits[pair] = diagnostics.same_seed_cycle_hits;
}

}  // namespace batch_detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
