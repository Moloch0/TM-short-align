#pragma once

#include "evaluate_four.hpp"
#include "single_pair.hpp"
#include "transitions.hpp"
#include "../search/seed_poses.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace batch_detail {

using namespace detail;

struct BatchSearchContext {
    std::vector<int> scales;
    double search_d0;

    BatchSearchContext(int length, double d0, int minimum_fragment_length,
                       int maximum_scale_count, TMScaleOrder scale_order)
        : scales(make_TMScaleSchedule(
              length, minimum_fragment_length, scale_order,
              maximum_scale_count)),
          search_d0(std::max(4.5, std::min(8.0, d0))) {}
};

inline void write_batch4_details(
    Batch4Workspace& workspace, int length, double d0,
    std::size_t first_pair, const double best[4],
    const double best_t[4][3], const double best_u[4][3][3],
    const TMSearchDiagnostics diagnostics[4],
    const TMScoreDetailBuffers& output) {
    compute_distances4(workspace, length, best_t, best_u);
    const double* distance2 = workspace.stream(12);
    const double inv_d02 = 1.0 / (d0 * d0);
    for (int lane = 0; lane < 4; ++lane) {
        const std::size_t pair = first_pair + static_cast<std::size_t>(lane);
        const std::size_t residue_offset = pair * static_cast<std::size_t>(length);
        double effective_count = 0.0;
        double squared_weight_sum = 0.0;
        double top3[3] = {0.0, 0.0, 0.0};
        for (int residue = 0; residue < length; ++residue) {
            const double value =
                distance2[static_cast<std::size_t>(residue) * 4 + lane];
            const double weight = 1.0 / (1.0 + value * inv_d02);
            const std::size_t index =
                residue_offset + static_cast<std::size_t>(residue);
            output.distances[index] = std::sqrt(value);
            output.weights[index] = weight;
            effective_count += weight;
            squared_weight_sum += weight * weight;
            update_top3(weight, top3);
        }

        const double top3_sum = top3[0] + top3[1] + top3[2];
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
                best_t[lane][row];
            for (int column = 0; column < 3; ++column) {
                output.rotations[rotation_offset + row * 3 + column] =
                    best_u[lane][column][row];
            }
        }
        output.winning_seed_lengths[pair] =
            diagnostics[lane].winning_seed_length;
        output.winning_seed_starts[pair] =
            diagnostics[lane].winning_seed_start;
        output.winning_seed_ends[pair] =
            diagnostics[lane].winning_seed_end;
        output.winning_refinement_iterations[pair] =
            diagnostics[lane].winning_refinement_iteration;
        output.winning_support_sizes[pair] =
            diagnostics[lane].winning_support_size;
        output.seed_counts[pair] = diagnostics[lane].seed_count;
        output.transition_evaluations[pair] =
            diagnostics[lane].transition_evaluations;
        output.cross_seed_cache_hits[pair] =
            diagnostics[lane].cross_seed_cache_hits;
        output.same_seed_cycle_hits[pair] =
            diagnostics[lane].same_seed_cycle_hits;
    }
}

template <bool CollectDetails, typename Transition>
inline void score_batch4(Batch4Workspace& workspace, const float* a, const float* b,
                  std::size_t pair_stride, int length, double d0,
                  const BatchSearchContext& context,
                  BatchTransitionCache<Transition> cache[4],
                  TMScaleStride scale_stride, double* output,
                  std::size_t first_pair = 0,
                  const TMScoreDetailBuffers* detail_output = NULL) {
    workspace.load(a, b, pair_stride, length);
    const int n_it = 20;
    const std::vector<int>& scales = context.scales;

    double origins_a[4][3], origins_b[4][3];
    for (int lane = 0; lane < 4; ++lane) {
        for (int axis = 0; axis < 3; ++axis) {
            origins_a[lane][axis] = workspace.stream(axis)[lane];
            origins_b[lane][axis] = workspace.stream(3 + axis)[lane];
        }
    }
    const std::size_t words = (length + 63) / 64;
    TMSupportKey support[4] = {TMSupportKey(words), TMSupportKey(words), TMSupportKey(words), TMSupportKey(words)};
    TMSupportKey previous[4] = {TMSupportKey(words), TMSupportKey(words), TMSupportKey(words), TMSupportKey(words)};
    for (int lane = 0; lane < 4; ++lane)
        cache[lane].reset(words, length * 8);
    TMSearchMoments moments[4];
    double t[4][3] = {};
    double u[4][3][3] = {};
    double best[4] = {-1.0, -1.0, -1.0, -1.0};
    double best_t[4][3] = {};
    double best_u[4][3][3] = {};
    TMSearchDiagnostics diagnostics[4];
    std::size_t seed[4] = {};
    const double search_d0 = context.search_d0;

    const auto record_best = [&](int lane, double candidate, int fragment,
                                 int start, int end, int iteration,
                                 int support_size) {
        if (candidate <= best[lane]) return;
        best[lane] = candidate;
        if (CollectDetails) {
            for (int row = 0; row < 3; ++row) {
                best_t[lane][row] = t[lane][row];
                for (int column = 0; column < 3; ++column) {
                    best_u[lane][row][column] = u[lane][row][column];
                }
            }
            diagnostics[lane].winning_seed_length = fragment;
            diagnostics[lane].winning_seed_start = start;
            diagnostics[lane].winning_seed_end = end;
            diagnostics[lane].winning_refinement_iteration = iteration;
            diagnostics[lane].winning_support_size = support_size;
        }
    };

    const auto refine_seed = [&](int lane_mask, int fragment,
                                 const int starts[4], const int ends[4]) {
        compute_distances4(workspace, length, t, u);
        double score[4] = {0.0, 0.0, 0.0, 0.0};
        evaluate4(workspace, length, lane_mask, search_d0 - 1.0, d0,
                  false, 0.0, support, moments, score);
        for (int lane = 0; lane < 4; ++lane) {
            if (!(lane_mask & (1 << lane))) continue;
            record_best(lane, score[lane], fragment, starts[lane],
                        ends[lane], 0, moments[lane].n);
            ++seed[lane];
            if (CollectDetails) ++diagnostics[lane].seed_count;
        }
        bool active[4] = {
            (lane_mask & 1) != 0, (lane_mask & 2) != 0,
            (lane_mask & 4) != 0, (lane_mask & 8) != 0,
        };
        for (int iteration = 0; iteration < n_it; ++iteration) {
            bool any = false;
            int evaluate_mask = 0;
            for (int lane = 0; lane < 4; ++lane) {
                if (!active[lane]) continue;
                Transition* found = cache[lane].find(support[lane]);
                if (found != NULL && found->last_seed == seed[lane]) {
                    if (CollectDetails)
                        ++diagnostics[lane].same_seed_cycle_hits;
                    active[lane] = false;
                    continue;
                }
                any = true;
                if (found != NULL) {
                    if (CollectDetails)
                        ++diagnostics[lane].cross_seed_cache_hits;
                    found->last_seed = seed[lane];
                    restore_batch_transition_pose(*found, t[lane], u[lane]);
                    score[lane] = found->score;
                    moments[lane] = found->next_moments;
                    const bool converged =
                        batch_transition_support_equals(
                            *found, support[lane]);
                    if (!converged)
                        restore_batch_transition_support(
                            *found, support[lane]);
                    else
                        active[lane] = false;
                    record_best(lane, score[lane], fragment, starts[lane],
                                ends[lane], iteration + 1,
                                moments[lane].n);
                } else {
                    KabschFromMoments(moments[lane], origins_a[lane],
                                      origins_b[lane], t[lane], u[lane]);
                    evaluate_mask |= 1 << lane;
                }
            }
            if (!any) break;
            if (evaluate_mask == 0) continue;
            for (int lane = 0; lane < 4; ++lane) {
                if (evaluate_mask & (1 << lane)) {
                    previous[lane].swap(support[lane]);
                }
            }
            compute_distances4(workspace, length, t, u);
            evaluate4(workspace, length, evaluate_mask,
                      search_d0 + 1.0, d0, false, 0.0,
                      support, moments, score);
            for (int lane = 0; lane < 4; ++lane) {
                if (!(evaluate_mask & (1 << lane))) continue;
                if (CollectDetails)
                    ++diagnostics[lane].transition_evaluations;
                const bool converged = support[lane] == previous[lane];
                Transition& transition =
                    cache[lane].insert(previous[lane]);
                save_batch_transition_support(transition, support[lane]);
                transition.next_moments = moments[lane];
                transition.score = score[lane];
                transition.last_seed = seed[lane];
                save_batch_transition_pose(transition, t[lane], u[lane]);
                clear_batch_transition_extra(transition);
                record_best(lane, score[lane], fragment, starts[lane],
                            ends[lane], iteration + 1, moments[lane].n);
                if (converged) active[lane] = false;
            }
        }
    };

    const double* x0 = workspace.stream(0);
    const double* x1 = workspace.stream(1);
    const double* x2 = workspace.stream(2);
    const double* y0 = workspace.stream(3);
    const double* y1 = workspace.stream(4);
    const double* y2 = workspace.stream(5);
    for (std::size_t scale = 0; scale < scales.size(); ++scale) {
        const int fragment = scales[scale];
        const int last = length - fragment;
        const int step = TMScaleWindowStep(fragment, 1, scale_stride);
        for (int start = 0;;) {
            int lane_mask = 15;
            if (fragment == 2) {
                lane_mask = 0;
                const int second = start + 1;
                for (int lane = 0; lane < 4; ++lane) {
                    const std::size_t first_offset =
                        static_cast<std::size_t>(start) * 4 + lane;
                    const std::size_t second_offset =
                        static_cast<std::size_t>(second) * 4 + lane;
                    const double point_a_first[3] = {
                        x0[first_offset], x1[first_offset], x2[first_offset]};
                    const double point_a_second[3] = {
                        x0[second_offset], x1[second_offset], x2[second_offset]};
                    const double point_b_first[3] = {
                        y0[first_offset], y1[first_offset], y2[first_offset]};
                    const double point_b_second[3] = {
                        y0[second_offset], y1[second_offset], y2[second_offset]};
                    if (TwoPointMidpointPose(
                            point_a_first, point_a_second,
                            point_b_first, point_b_second,
                            t[lane], u[lane]))
                        lane_mask |= 1 << lane;
                }
            } else {
                for (int lane = 0; lane < 4; ++lane) {
                    const TMSearchMoments fm = subtract_TMSearchMoments(
                        workspace.prefix[lane][start + fragment],
                        workspace.prefix[lane][start]);
                    KabschFromMoments(
                        fm, origins_a[lane], origins_b[lane],
                        t[lane], u[lane]);
                }
            }
            const int starts[4] = {start, start, start, start};
            const int ends[4] = {
                start + fragment - 1, start + fragment - 1,
                start + fragment - 1, start + fragment - 1,
            };
            if (lane_mask != 0)
                refine_seed(lane_mask, fragment, starts, ends);
            if (start == last) break;
            start += step;
            if (start > last) start = last;
        }
    }
    for (int lane = 0; lane < 4; ++lane) output[lane] = best[lane];
    if (CollectDetails) {
        write_batch4_details(workspace, length, d0, first_pair, best,
                             best_t, best_u, diagnostics, *detail_output);
    }
}

}  // namespace batch_detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
