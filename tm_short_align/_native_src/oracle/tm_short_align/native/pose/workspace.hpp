#pragma once

#include "distance_kernels.hpp"
#include "fit_bank.hpp"
#include "settings.hpp"
#include "transitions.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

using tm_score::detail::add_TMSearchMoment;
using tm_score::detail::clear_TMSearchMoments;

struct alignas(64) ShortPoseSearchWorkspace {
    std::array<std::array<double, 32>, 13> streams{};
    // Candidate pose evaluation is the hot path.  Keep a compact float32 SoA
    // copy so AVX2/AVX-512 can process 8/16 points per vector.  The double
    // streams above remain the source for Kabsch fitting and moment sums.
    std::array<std::array<float, 32>, 6> candidate_streams{};
    std::array<TMSearchMoments, 33> prefix;
    std::array<TMSearchMoments, 32> rank_moments;
    TMSearchMoments full_moments;
    std::array<int, 32> query_indices{};
    std::array<int, 32> target_indices{};
    std::uint32_t query_mask = 0U;
    std::uint32_t target_mask = 0U;
    int matched_length = 0;
    ShortDistanceKernel distance_kernel = resolve_short_distance_kernel();
    CandidateDistanceKernel candidate_distance_kernel =
        resolve_candidate_distance_kernel();
    SupportMaskKernel support_mask_kernel = resolve_support_mask_kernel();
    ScoreSupportKernel score_support_kernel =
        resolve_score_support_kernel();
    ShortTransitionCache cache;
    ParentTransitionCache parent_transitions;
};

inline ShortPoseSearchWorkspace& short_search_workspace(
    TMPoseWorkspace& workspace
) {
    if (!workspace.short_search_workspace) {
        workspace.short_search_workspace =
            std::make_shared<ShortPoseSearchWorkspace>();
    }
    return *static_cast<ShortPoseSearchWorkspace*>(
        workspace.short_search_workspace.get()
    );
}

inline void load_short_correspondence(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    ShortPoseSearchWorkspace& workspace
) {
    int query_count = 0;
    int target_count = 0;
    for (int index = 0; index < query_length; ++index) {
        if ((query_mask & (std::uint32_t{1} << index)) != 0U) {
            workspace.query_indices[query_count++] = index;
        }
    }
    for (int index = 0; index < target_length; ++index) {
        if ((target_mask & (std::uint32_t{1} << index)) != 0U) {
            workspace.target_indices[target_count++] = index;
        }
    }
    if (
        matched_length <= 0
        || matched_length > 32
        || query_count != matched_length
        || target_count != matched_length
    ) {
        throw std::invalid_argument(
            "correspondence masks disagree with matched_length"
        );
    }

    double* x0 = workspace.streams[0].data();
    double* x1 = workspace.streams[1].data();
    double* x2 = workspace.streams[2].data();
    double* y0 = workspace.streams[3].data();
    double* y1 = workspace.streams[4].data();
    double* y2 = workspace.streams[5].data();
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + workspace.query_indices[rank] * 3;
        const Scalar* y = target + workspace.target_indices[rank] * 3;
        x0[rank] = x[0];
        x1[rank] = x[1];
        x2[rank] = x[2];
        y0[rank] = y[0];
        y1[rank] = y[1];
        y2[rank] = y[2];
        workspace.candidate_streams[0][rank] = x[0];
        workspace.candidate_streams[1][rank] = x[1];
        workspace.candidate_streams[2][rank] = x[2];
        workspace.candidate_streams[3][rank] = y[0];
        workspace.candidate_streams[4][rank] = y[1];
        workspace.candidate_streams[5][rank] = y[2];
    }

    const double origin_x[3] = {x0[0], x1[0], x2[0]};
    const double origin_y[3] = {y0[0], y1[0], y2[0]};
    double* xs0 = workspace.streams[6].data();
    double* xs1 = workspace.streams[7].data();
    double* xs2 = workspace.streams[8].data();
    double* ys0 = workspace.streams[9].data();
    double* ys1 = workspace.streams[10].data();
    double* ys2 = workspace.streams[11].data();
    clear_TMSearchMoments(workspace.prefix[0]);
    for (int rank = 0; rank < matched_length; ++rank) {
        xs0[rank] = x0[rank] - origin_x[0];
        xs1[rank] = x1[rank] - origin_x[1];
        xs2[rank] = x2[rank] - origin_x[2];
        ys0[rank] = y0[rank] - origin_y[0];
        ys1[rank] = y1[rank] - origin_y[1];
        ys2[rank] = y2[rank] - origin_y[2];
        workspace.prefix[rank + 1] = workspace.prefix[rank];
        const double x[3] = {x0[rank], x1[rank], x2[rank]};
        const double y[3] = {y0[rank], y1[rank], y2[rank]};
        add_TMSearchMoment(
            workspace.prefix[rank + 1],
            x,
            y,
            origin_x,
            origin_y
        );
        clear_TMSearchMoments(workspace.rank_moments[rank]);
        add_TMSearchMoment(
            workspace.rank_moments[rank],
            x,
            y,
            origin_x,
            origin_y
        );
    }
    workspace.query_mask = query_mask;
    workspace.target_mask = target_mask;
    workspace.matched_length = matched_length;
}

inline void load_short_full_correspondence(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    ShortPoseSearchWorkspace& workspace
) {
    int query_count = 0;
    int target_count = 0;
    for (int index = 0; index < query_length; ++index) {
        if ((query_mask & (std::uint32_t{1} << index)) != 0U) {
            workspace.query_indices[query_count++] = index;
        }
    }
    for (int index = 0; index < target_length; ++index) {
        if ((target_mask & (std::uint32_t{1} << index)) != 0U) {
            workspace.target_indices[target_count++] = index;
        }
    }
    if (
        matched_length <= 0
        || matched_length > 32
        || query_count != matched_length
        || target_count != matched_length
    ) {
        throw std::invalid_argument(
            "correspondence masks disagree with matched_length"
        );
    }

    double* x0 = workspace.streams[0].data();
    double* x1 = workspace.streams[1].data();
    double* x2 = workspace.streams[2].data();
    double* y0 = workspace.streams[3].data();
    double* y1 = workspace.streams[4].data();
    double* y2 = workspace.streams[5].data();
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + workspace.query_indices[rank] * 3;
        const Scalar* y = target + workspace.target_indices[rank] * 3;
        x0[rank] = x[0];
        x1[rank] = x[1];
        x2[rank] = x[2];
        y0[rank] = y[0];
        y1[rank] = y[1];
        y2[rank] = y[2];
        workspace.candidate_streams[0][rank] = x[0];
        workspace.candidate_streams[1][rank] = x[1];
        workspace.candidate_streams[2][rank] = x[2];
        workspace.candidate_streams[3][rank] = y[0];
        workspace.candidate_streams[4][rank] = y[1];
        workspace.candidate_streams[5][rank] = y[2];
    }

    const double origin_x[3] = {x0[0], x1[0], x2[0]};
    const double origin_y[3] = {y0[0], y1[0], y2[0]};
    clear_TMSearchMoments(workspace.full_moments);
    for (int rank = 0; rank < matched_length; ++rank) {
        const double x[3] = {x0[rank], x1[rank], x2[rank]};
        const double y[3] = {y0[rank], y1[rank], y2[rank]};
        add_TMSearchMoment(
            workspace.full_moments, x, y, origin_x, origin_y
        );
        clear_TMSearchMoments(workspace.rank_moments[rank]);
        add_TMSearchMoment(
            workspace.rank_moments[rank], x, y, origin_x, origin_y
        );
    }
    workspace.query_mask = query_mask;
    workspace.target_mask = target_mask;
    workspace.matched_length = matched_length;
}

inline void add_precomputed_moment(
    TMSearchMoments& destination,
    const TMSearchMoments& contribution
) {
    for (int axis = 0; axis < 3; ++axis) {
        destination.sx[axis] += contribution.sx[axis];
        destination.sy[axis] += contribution.sy[axis];
        for (int target_axis = 0; target_axis < 3; ++target_axis) {
            destination.sxy[axis][target_axis] +=
                contribution.sxy[axis][target_axis];
        }
    }
    destination.n += contribution.n;
}

inline TMSearchMoments gather_rank_moments(
    const ShortPoseSearchWorkspace& workspace, std::uint32_t support
) {
    TMSearchMoments moments;
    clear_TMSearchMoments(moments);
    for (; support != 0U; support &= support - 1U) {
        add_precomputed_moment(moments, workspace.rank_moments[__builtin_ctz(support)]);
    }
    return moments;
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
