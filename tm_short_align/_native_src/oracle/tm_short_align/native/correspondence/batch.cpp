#include "../internal.hpp"
#include "score_order.hpp"
#include "topology.hpp"
#include "zero_gap.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

using correspondence_detail::kScoreTolerance;
using correspondence_detail::masks_lex_less;
using correspondence_detail::prepare_topology_plan;
using correspondence_detail::run_zero_gap_batched_dp;
using correspondence_detail::same_length_better;

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("avx2,fma", "default")))
#endif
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
        || !std::isfinite(gap_open)
        || gap_open > 0.0
    ) {
        throw std::invalid_argument(
            "invalid batched TM correspondence DP configuration"
        );
    }

    const std::size_t lanes = static_cast<std::size_t>(pose_count);
    const DPTopologyPlan& topology = prepare_topology_plan(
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
    const double inverse_d02 = 1.0 / (alignment_d0 * alignment_d0);
    workspace.weights.resize(topology.weight_positions * lanes);
    ResultScalar* aligned0 = workspace.aligned.data();
    ResultScalar* aligned1 = aligned0 + lanes;
    ResultScalar* aligned2 = aligned1 + lanes;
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
        const int first_target = topology.weight_first_target[i];
        const int target_end = topology.weight_target_end[i];
        for (int j = first_target; j < target_end; ++j) {
            const Scalar* point = target + j * 3;
            double* weights = workspace.weights.data()
                + (
                    topology.weight_row_offsets[i]
                    + static_cast<std::size_t>(j - first_target)
                ) * lanes;
#pragma omp simd
            for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
                const double dx = static_cast<double>(aligned0[pose_index])
                    - point[0];
                const double dy = static_cast<double>(aligned1[pose_index])
                    - point[1];
                const double dz = static_cast<double>(aligned2[pose_index])
                    - point[2];
                const double distance2 = dx * dx + dy * dy + dz * dz;
                weights[pose_index] = 1.0 / (
                    1.0 + distance2 * inverse_d02
                );
            }
        }
    }

    if (gap_open == 0.0) {
        run_zero_gap_batched_dp(
            pose_count,
            topology,
            workspace,
            results
        );
        return;
    }

    // State coordinates are (matched_length, deleted_query, deleted_target),
    // where i = matched_length + deleted_query and likewise for j.  States
    // outside these compact deletion bounds cannot possibly reach the required
    // minimum cardinality and are therefore irrelevant to every legal terminal.
    const int deletion_columns = topology.deletion_columns;
    const std::size_t compact_plane = topology.compact_plane;
    const std::size_t plane_values = compact_plane * lanes;
    const double negative_infinity =
        -std::numeric_limits<double>::infinity();

    workspace.previous_match_score.assign(
        plane_values, negative_infinity
    );
    workspace.previous_gap_score.assign(plane_values, 0.0);
    workspace.current_match_score.resize(plane_values);
    workspace.current_gap_score.resize(plane_values);
    workspace.previous_match_query_mask.assign(plane_values, 0U);
    workspace.previous_match_target_mask.assign(plane_values, 0U);
    workspace.previous_gap_query_mask.assign(plane_values, 0U);
    workspace.previous_gap_target_mask.assign(plane_values, 0U);
    workspace.current_match_query_mask.resize(plane_values);
    workspace.current_match_target_mask.resize(plane_values);
    workspace.current_gap_query_mask.resize(plane_values);
    workspace.current_gap_target_mask.resize(plane_values);
    workspace.best_score.assign(pose_count, negative_infinity);
    workspace.best_query_mask.assign(pose_count, 0U);
    workspace.best_target_mask.assign(pose_count, 0U);
    workspace.best_matched_length.assign(pose_count, -1);

    for (int matched_length = 1;
         matched_length <= max_matches;
         ++matched_length) {
        const int maximum_query_deletions =
            query_length - std::max(min_matches, matched_length);
        const int maximum_target_deletions =
            target_length - std::max(min_matches, matched_length);
        for (int deleted_query = 0;
             deleted_query <= maximum_query_deletions;
             ++deleted_query) {
            for (int deleted_target = 0;
                 deleted_target <= maximum_target_deletions;
                 ++deleted_target) {
                const std::size_t state = (
                    static_cast<std::size_t>(deleted_query)
                        * deletion_columns
                    + deleted_target
                ) * lanes;
                const int query_index =
                    matched_length + deleted_query - 1;
                const int target_index =
                    matched_length + deleted_target - 1;
                const std::uint32_t query_bit =
                    std::uint32_t{1} << query_index;
                const std::uint32_t target_bit =
                    std::uint32_t{1} << target_index;
                const double* weights = workspace.weights.data()
                    + (
                        topology.weight_row_offsets[query_index]
                        + static_cast<std::size_t>(
                            target_index
                            - topology.weight_first_target[query_index]
                        )
                    ) * lanes;

                for (int pose_index = 0;
                     pose_index < pose_count;
                     ++pose_index) {
                    const std::size_t lane = state
                        + static_cast<std::size_t>(pose_index);
                    double best_score = negative_infinity;
                    std::uint32_t best_query_mask = 0U;
                    std::uint32_t best_target_mask = 0U;

                    const double from_match =
                        workspace.previous_match_score[lane];
                    if (std::isfinite(from_match)) {
                        best_score = from_match + weights[pose_index];
                        best_query_mask =
                            workspace.previous_match_query_mask[lane]
                            | query_bit;
                        best_target_mask =
                            workspace.previous_match_target_mask[lane]
                            | target_bit;
                    }
                    const double from_gap =
                        workspace.previous_gap_score[lane];
                    if (std::isfinite(from_gap)) {
                        const double candidate_score =
                            from_gap + weights[pose_index];
                        const std::uint32_t candidate_query_mask =
                            workspace.previous_gap_query_mask[lane]
                            | query_bit;
                        const std::uint32_t candidate_target_mask =
                            workspace.previous_gap_target_mask[lane]
                            | target_bit;
                        if (
                            !std::isfinite(best_score)
                            || same_length_better(
                                candidate_score,
                                candidate_query_mask,
                                candidate_target_mask,
                                best_score,
                                best_query_mask,
                                best_target_mask
                            )
                        ) {
                            best_score = candidate_score;
                            best_query_mask = candidate_query_mask;
                            best_target_mask = candidate_target_mask;
                        }
                    }
                    workspace.current_match_score[lane] = best_score;
                    workspace.current_match_query_mask[lane] = best_query_mask;
                    workspace.current_match_target_mask[lane] = best_target_mask;
                }

                for (int pose_index = 0;
                     pose_index < pose_count;
                     ++pose_index) {
                    const std::size_t lane = state
                        + static_cast<std::size_t>(pose_index);
                    double best_score = negative_infinity;
                    std::uint32_t best_query_mask = 0U;
                    std::uint32_t best_target_mask = 0U;
                    const auto consider_source = [
                        &best_score,
                        &best_query_mask,
                        &best_target_mask
                    ](
                        double candidate_score,
                        std::uint32_t candidate_query_mask,
                        std::uint32_t candidate_target_mask
                    ) {
                        if (
                            std::isfinite(candidate_score)
                            && (
                                !std::isfinite(best_score)
                                || same_length_better(
                                    candidate_score,
                                    candidate_query_mask,
                                    candidate_target_mask,
                                    best_score,
                                    best_query_mask,
                                    best_target_mask
                                )
                            )
                        ) {
                            best_score = candidate_score;
                            best_query_mask = candidate_query_mask;
                            best_target_mask = candidate_target_mask;
                        }
                    };

                    if (deleted_query > 0) {
                        const std::size_t up = lane
                            - static_cast<std::size_t>(deletion_columns)
                                * lanes;
                        consider_source(
                            workspace.current_gap_score[up],
                            workspace.current_gap_query_mask[up],
                            workspace.current_gap_target_mask[up]
                        );
                    }
                    if (deleted_target > 0) {
                        const std::size_t left = lane - lanes;
                        consider_source(
                            workspace.current_gap_score[left],
                            workspace.current_gap_query_mask[left],
                            workspace.current_gap_target_mask[left]
                        );
                    }
                    if (deleted_query > 0) {
                        const std::size_t up = lane
                            - static_cast<std::size_t>(deletion_columns)
                                * lanes;
                        const double source =
                            workspace.current_match_score[up];
                        consider_source(
                            std::isfinite(source)
                                ? source + gap_open
                                : negative_infinity,
                            workspace.current_match_query_mask[up],
                            workspace.current_match_target_mask[up]
                        );
                    }
                    if (deleted_target > 0) {
                        const std::size_t left = lane - lanes;
                        const double source =
                            workspace.current_match_score[left];
                        consider_source(
                            std::isfinite(source)
                                ? source + gap_open
                                : negative_infinity,
                            workspace.current_match_query_mask[left],
                            workspace.current_match_target_mask[left]
                        );
                    }
                    workspace.current_gap_score[lane] = best_score;
                    workspace.current_gap_query_mask[lane] = best_query_mask;
                    workspace.current_gap_target_mask[lane] = best_target_mask;
                }
            }
        }

        if (matched_length >= min_matches) {
            const int terminal_query_deletions =
                query_length - matched_length;
            const int terminal_target_deletions =
                target_length - matched_length;
            const std::size_t terminal = (
                static_cast<std::size_t>(terminal_query_deletions)
                    * deletion_columns
                + terminal_target_deletions
            ) * lanes;
            for (int pose_index = 0;
                 pose_index < pose_count;
                 ++pose_index) {
                const std::size_t lane = terminal
                    + static_cast<std::size_t>(pose_index);
                double candidate_score =
                    workspace.current_match_score[lane];
                std::uint32_t candidate_query_mask =
                    workspace.current_match_query_mask[lane];
                std::uint32_t candidate_target_mask =
                    workspace.current_match_target_mask[lane];
                if (
                    std::isfinite(workspace.current_gap_score[lane])
                    && (
                        !std::isfinite(candidate_score)
                        || same_length_better(
                            workspace.current_gap_score[lane],
                            workspace.current_gap_query_mask[lane],
                            workspace.current_gap_target_mask[lane],
                            candidate_score,
                            candidate_query_mask,
                            candidate_target_mask
                        )
                    )
                ) {
                    candidate_score = workspace.current_gap_score[lane];
                    candidate_query_mask =
                        workspace.current_gap_query_mask[lane];
                    candidate_target_mask =
                        workspace.current_gap_target_mask[lane];
                }

                const int previous_length =
                    workspace.best_matched_length[pose_index];
                const bool better_score = candidate_score
                    > workspace.best_score[pose_index] + kScoreTolerance;
                const bool tied_score = !better_score
                    && !(workspace.best_score[pose_index]
                        > candidate_score + kScoreTolerance);
                if (
                    std::isfinite(candidate_score)
                    && (
                        previous_length < 0
                        || better_score
                        || (
                            tied_score
                            && (
                                matched_length > previous_length
                                || (
                                    matched_length == previous_length
                                    && masks_lex_less(
                                        candidate_query_mask,
                                        candidate_target_mask,
                                        workspace.best_query_mask[pose_index],
                                        workspace.best_target_mask[pose_index]
                                    )
                                )
                            )
                        )
                    )
                ) {
                    workspace.best_score[pose_index] = candidate_score;
                    workspace.best_query_mask[pose_index] =
                        candidate_query_mask;
                    workspace.best_target_mask[pose_index] =
                        candidate_target_mask;
                    workspace.best_matched_length[pose_index] = matched_length;
                }
            }
        }

        workspace.previous_match_score.swap(
            workspace.current_match_score
        );
        workspace.previous_gap_score.swap(workspace.current_gap_score);
        workspace.previous_match_query_mask.swap(
            workspace.current_match_query_mask
        );
        workspace.previous_match_target_mask.swap(
            workspace.current_match_target_mask
        );
        workspace.previous_gap_query_mask.swap(
            workspace.current_gap_query_mask
        );
        workspace.previous_gap_target_mask.swap(
            workspace.current_gap_target_mask
        );
    }

    for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
        if (workspace.best_matched_length[pose_index] < 0) {
            throw std::runtime_error(
                "batched TM correspondence DP produced no legal alignment"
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
        // The compact recurrence enforces cardinality directly, so the old
        // unconstrained-then-fallback phase no longer exists.
    }
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
