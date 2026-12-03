#pragma once

#include "workspace.hpp"
#include "../../../tm_score/score_mode.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

inline void evaluate_short_search_pose(
    ShortPoseSearchWorkspace& workspace,
    int matched_length,
    const double translation[3],
    const double rotation[3][3],
    double cutoff,
    std::uint32_t& support,
    TMSearchMoments& moments,
    double& score
) {
    double* distance2 = workspace.streams[12].data();
    workspace.distance_kernel(
        workspace.streams[0].data(),
        workspace.streams[1].data(),
        workspace.streams[2].data(),
        workspace.streams[3].data(),
        workspace.streams[4].data(),
        workspace.streams[5].data(),
        matched_length,
        translation,
        rotation,
        distance2
    );

    const double inverse_d02 = 1.0 / (
        tm_score::kShortScoreD0 * tm_score::kShortScoreD0
    );
    int relaxation = 0;
    while (true) {
        const bool compute_score = relaxation == 0;
        const double relaxed_cutoff = cutoff + 0.5 * relaxation;
        const double cutoff2 = relaxed_cutoff * relaxed_cutoff;
        double score_sum = 0.0;
        if (compute_score) {
            score_sum = workspace.score_support_kernel(
                distance2,
                matched_length,
                inverse_d02,
                cutoff2,
                support
            );
        } else {
            support = workspace.support_mask_kernel(
                distance2, matched_length, cutoff2
            );
        }
        clear_TMSearchMoments(moments);
        std::uint32_t remaining = support;
        while (remaining != 0U) {
            const int rank = __builtin_ctz(remaining);
            add_precomputed_moment(
                moments, workspace.rank_moments[rank]
            );
            remaining &= remaining - 1U;
        }
        if (compute_score) {
            score = score_sum / matched_length;
        }
        if (moments.n >= 3 || matched_length <= 3) {
            break;
        }
        ++relaxation;
    }
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
