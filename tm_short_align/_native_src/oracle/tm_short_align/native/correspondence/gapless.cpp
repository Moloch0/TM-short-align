#include "../internal.hpp"
#include "score_order.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace {

using correspondence_detail::kScoreTolerance;
using correspondence_detail::masks_lex_less;

std::uint32_t contiguous_mask(int start, int length) {
    if (length == 32) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return ((std::uint32_t{1} << length) - 1U) << start;
}

const GaplessTopologyPlan& prepare_gapless_topology_plan(
    BatchedDPWorkspace& workspace,
    int query_length,
    int target_length,
    int min_matches,
    int max_matches
) {
    GaplessTopologyPlan& plan = workspace.gapless_topology_plan;
    if (
        workspace.gapless_topology_plan_valid
        && plan.query_length == query_length
        && plan.target_length == target_length
        && plan.min_matches == min_matches
        && plan.max_matches == max_matches
    ) {
        return plan;
    }

    plan = GaplessTopologyPlan{};
    plan.query_length = query_length;
    plan.target_length = target_length;
    plan.min_matches = min_matches;
    plan.max_matches = max_matches;
    plan.minimum_diagonal = min_matches - query_length;
    const int maximum_diagonal = target_length - min_matches;
    plan.diagonal_count = maximum_diagonal
        - plan.minimum_diagonal + 1;
    std::fill(
        plan.diagonal_ring_offset.begin(),
        plan.diagonal_ring_offset.end(),
        -1
    );

    for (int query_index = 0;
         query_index < query_length;
         ++query_index) {
        plan.row_first_target[query_index] = std::max(
            0, query_index + plan.minimum_diagonal
        );
        plan.row_target_end[query_index] = std::min(
            target_length, query_index + maximum_diagonal + 1
        );
    }

    std::size_t ring_positions = 0;
    for (int diagonal_index = 0;
         diagonal_index < plan.diagonal_count;
         ++diagonal_index) {
        const int diagonal = plan.minimum_diagonal + diagonal_index;
        const int query_start = std::max(0, -diagonal);
        const int target_start = std::max(0, diagonal);
        const int length = std::min(
            query_length - query_start,
            target_length - target_start
        );
        plan.diagonal_query_start[diagonal_index] = query_start;
        plan.diagonal_target_start[diagonal_index] = target_start;
        plan.diagonal_length[diagonal_index] = length;
        if (length > max_matches) {
            plan.diagonal_ring_offset[diagonal_index] =
                static_cast<int>(ring_positions);
            ring_positions += static_cast<std::size_t>(max_matches);
        }
    }
    plan.ring_positions = ring_positions;
    workspace.gapless_topology_plan_valid = true;
    return plan;
}

}  // namespace

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("avx2,fma", "default")))
#endif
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
) {
    if (pose_count <= 0) {
        return;
    }
    if (
        query_length <= 0
        || target_length <= 0
        || query_length > 32
        || target_length > 32
        || min_matches <= 0
        || max_matches < min_matches
        || max_matches > std::min(query_length, target_length)
        || !(alignment_d0 > 0.0)
        || !std::isfinite(alignment_d0)
    ) {
        throw std::invalid_argument(
            "invalid batched gapless TM correspondence configuration"
        );
    }

    const std::size_t lanes = static_cast<std::size_t>(pose_count);
    const GaplessTopologyPlan& topology = prepare_gapless_topology_plan(
        workspace,
        query_length,
        target_length,
        min_matches,
        max_matches
    );
    workspace.aligned.resize(3 * lanes);
    workspace.pose_parameters.resize(12 * lanes);
    for (int parameter = 0; parameter < 12; ++parameter) {
        ResultScalar* stream = workspace.pose_parameters.data()
            + static_cast<std::size_t>(parameter) * lanes;
#pragma omp simd
        for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
            const Pose& pose = poses[static_cast<std::size_t>(pose_index)];
            stream[pose_index] = parameter < 9
                ? pose.rotation[parameter]
                : pose.translation[parameter - 9];
        }
    }

    const ResultScalar* rotation0 = workspace.pose_parameters.data();
    const ResultScalar* rotation1 = rotation0 + lanes;
    const ResultScalar* rotation2 = rotation1 + lanes;
    const ResultScalar* rotation3 = rotation2 + lanes;
    const ResultScalar* rotation4 = rotation3 + lanes;
    const ResultScalar* rotation5 = rotation4 + lanes;
    const ResultScalar* rotation6 = rotation5 + lanes;
    const ResultScalar* rotation7 = rotation6 + lanes;
    const ResultScalar* rotation8 = rotation7 + lanes;
    const ResultScalar* translation0 = rotation8 + lanes;
    const ResultScalar* translation1 = translation0 + lanes;
    const ResultScalar* translation2 = translation1 + lanes;
    ResultScalar* aligned0 = workspace.aligned.data();
    ResultScalar* aligned1 = aligned0 + lanes;
    ResultScalar* aligned2 = aligned1 + lanes;
    const double inverse_d02 = 1.0 / (alignment_d0 * alignment_d0);
    const double negative_infinity =
        -std::numeric_limits<double>::infinity();

    workspace.diagonal_sums.assign(
        static_cast<std::size_t>(topology.diagonal_count) * lanes,
        0.0
    );
    workspace.diagonal_ring.resize(topology.ring_positions * lanes);
    workspace.best_score.assign(pose_count, negative_infinity);
    workspace.best_query_mask.assign(pose_count, 0U);
    workspace.best_target_mask.assign(pose_count, 0U);
    workspace.best_matched_length.assign(pose_count, -1);

    for (int i = 0; i < query_length; ++i) {
        const Scalar* query_point = query + i * 3;
#pragma omp simd
        for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
            aligned0[pose_index] = query_point[0] * rotation0[pose_index]
                + query_point[1] * rotation3[pose_index]
                + query_point[2] * rotation6[pose_index]
                + translation0[pose_index];
            aligned1[pose_index] = query_point[0] * rotation1[pose_index]
                + query_point[1] * rotation4[pose_index]
                + query_point[2] * rotation7[pose_index]
                + translation1[pose_index];
            aligned2[pose_index] = query_point[0] * rotation2[pose_index]
                + query_point[1] * rotation5[pose_index]
                + query_point[2] * rotation8[pose_index]
                + translation2[pose_index];
        }

        const int first_target = topology.row_first_target[i];
        const int target_end = topology.row_target_end[i];
        for (int j = first_target; j < target_end; ++j) {
            const int diagonal_index = j - i
                - topology.minimum_diagonal;
            const int diagonal_position = i
                - topology.diagonal_query_start[diagonal_index];
            const int diagonal_length =
                topology.diagonal_length[diagonal_index];
            double* sums = workspace.diagonal_sums.data()
                + static_cast<std::size_t>(diagonal_index) * lanes;
            const Scalar* point = target + j * 3;
            const int ring_offset =
                topology.diagonal_ring_offset[diagonal_index];
            double* ring = ring_offset >= 0
                ? workspace.diagonal_ring.data()
                    + static_cast<std::size_t>(
                        ring_offset
                        + diagonal_position % max_matches
                    ) * lanes
                : nullptr;

            if (ring == nullptr) {
#pragma omp simd
                for (int pose_index = 0;
                     pose_index < pose_count;
                     ++pose_index) {
                    const double dx =
                        static_cast<double>(aligned0[pose_index]) - point[0];
                    const double dy =
                        static_cast<double>(aligned1[pose_index]) - point[1];
                    const double dz =
                        static_cast<double>(aligned2[pose_index]) - point[2];
                    const double distance2 = dx * dx + dy * dy + dz * dz;
                    sums[pose_index] += 1.0 / (
                        1.0 + distance2 * inverse_d02
                    );
                }
            } else if (diagonal_position < max_matches) {
#pragma omp simd
                for (int pose_index = 0;
                     pose_index < pose_count;
                     ++pose_index) {
                    const double dx =
                        static_cast<double>(aligned0[pose_index]) - point[0];
                    const double dy =
                        static_cast<double>(aligned1[pose_index]) - point[1];
                    const double dz =
                        static_cast<double>(aligned2[pose_index]) - point[2];
                    const double distance2 = dx * dx + dy * dy + dz * dz;
                    const double weight = 1.0 / (
                        1.0 + distance2 * inverse_d02
                    );
                    sums[pose_index] += weight;
                    ring[pose_index] = weight;
                }
            } else {
#pragma omp simd
                for (int pose_index = 0;
                     pose_index < pose_count;
                     ++pose_index) {
                    const double dx =
                        static_cast<double>(aligned0[pose_index]) - point[0];
                    const double dy =
                        static_cast<double>(aligned1[pose_index]) - point[1];
                    const double dz =
                        static_cast<double>(aligned2[pose_index]) - point[2];
                    const double distance2 = dx * dx + dy * dy + dz * dz;
                    const double weight = 1.0 / (
                        1.0 + distance2 * inverse_d02
                    );
                    sums[pose_index] += weight - ring[pose_index];
                    ring[pose_index] = weight;
                }
            }

            const bool complete_short_diagonal =
                diagonal_length <= max_matches
                && diagonal_position + 1 == diagonal_length;
            const bool complete_capped_window =
                diagonal_length > max_matches
                && diagonal_position + 1 >= max_matches;
            if (!complete_short_diagonal && !complete_capped_window) {
                continue;
            }

            const int matched_length = std::min(
                diagonal_length, max_matches
            );
            const int query_start = i - matched_length + 1;
            const int target_start = j - matched_length + 1;
            const std::uint32_t query_mask = contiguous_mask(
                query_start, matched_length
            );
            const std::uint32_t target_mask = contiguous_mask(
                target_start, matched_length
            );
            for (int pose_index = 0;
                 pose_index < pose_count;
                 ++pose_index) {
                const double candidate_score = sums[pose_index];
                const double best_score = workspace.best_score[pose_index];
                const int best_length =
                    workspace.best_matched_length[pose_index];
                const bool better_score = candidate_score
                    > best_score + kScoreTolerance;
                const bool tied_score = !better_score
                    && !(best_score > candidate_score + kScoreTolerance);
                if (
                    best_length < 0
                    || better_score
                    || (
                        tied_score
                        && (
                            matched_length > best_length
                            || (
                                matched_length == best_length
                                && masks_lex_less(
                                    query_mask,
                                    target_mask,
                                    workspace.best_query_mask[pose_index],
                                    workspace.best_target_mask[pose_index]
                                )
                            )
                        )
                    )
                ) {
                    workspace.best_score[pose_index] = candidate_score;
                    workspace.best_query_mask[pose_index] = query_mask;
                    workspace.best_target_mask[pose_index] = target_mask;
                    workspace.best_matched_length[pose_index] = matched_length;
                }
            }
        }
    }

    for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
        if (workspace.best_matched_length[pose_index] < 0) {
            throw std::runtime_error(
                "batched gapless TM correspondence alignment produced no "
                "legal alignment"
            );
        }
        DPResult& result = results[pose_index];
        result.score_sum = workspace.best_score[pose_index];
        result.query_mask = workspace.best_query_mask[pose_index];
        result.target_mask = workspace.best_target_mask[pose_index];
        result.matched_length = workspace.best_matched_length[pose_index];
        result.code = correspondence_code(
            result.query_mask,
            result.target_mask,
            query_length,
            target_length
        );
    }
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
