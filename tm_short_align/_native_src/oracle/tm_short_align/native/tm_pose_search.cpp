#include "internal.hpp"
#include "pose/geometry.hpp"
#include "pose/search.hpp"
#include "pose/workspace.hpp"
#include "../../tm_score/score_mode.hpp"
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

using namespace pose_detail;

void configure_fit_bank(
    TMPoseWorkspace& workspace,
    bool requested
) {
    workspace.use_fit_bank = requested && fit_bank_hardware_supported();
    if (workspace.use_fit_bank) {
        round_local_fit_bank(workspace).reset_round();
    }
}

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
) {
    if (minimum_fragment_length < 2) {
        throw std::invalid_argument(
            "minimum correspondence fragment length must be at least two"
        );
    }
    ShortPoseSearchWorkspace& short_workspace =
        short_search_workspace(workspace);
    short_workspace.parent_transitions.reset(
        8, workspace.reuse_gapless_buffers
    );
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    if (correspondence_pose_solver == CorrespondencePoseSolver::FullRefine) {
        search_full_seed(
            query, target, query_length, target_length, query_mask,
            target_mask, matched_length, translation, rotation, workspace
        );
    } else {
        search_fragment_seeds(
            query, target, query_length, target_length, query_mask,
            target_mask, matched_length, minimum_fragment_length,
            scale_order, translation, rotation, workspace
        );
    }

    Pose pose;
    tm_matrix_to_row_pose(translation, rotation, pose);
    PoseRefinementResult result = evaluate_correspondence_pose(
        query,
        target,
        query_length,
        target_length,
        query_mask,
        target_mask,
        matched_length,
        pose,
        tm_score::kShortScoreD0,
        static_cast<double>(matched_length),
        workspace
    );
    return result;
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
