#include "../internal.hpp"
#include "geometry.hpp"
#include "workspace.hpp"
#include <cmath>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

using namespace pose_detail;
using tm_score::detail::KabschFromMoments;

namespace {

SupportEvaluation evaluate_with_support(
    const Scalar* query,
    const Scalar* target,
    const Pose& pose,
    double d0,
    double normalization_length,
    double cutoff,
    TMPoseWorkspace& workspace
) {
    const int matched_length = static_cast<int>(
        workspace.query_indices.size()
    );
    workspace.coordinates.resize(matched_length);
    const double inverse_d02 = 1.0 / (d0 * d0);
    double score_sum = 0.0;
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + workspace.query_indices[rank] * 3;
        const Scalar* y = target + workspace.target_indices[rank] * 3;
        const double distance2 = squared_residual(x, y, pose);
        workspace.coordinates[rank] = distance2;
        score_sum += 1.0 / (1.0 + distance2 * inverse_d02);
    }

    const int first_query = workspace.query_indices.front();
    const int first_target = workspace.target_indices.front();
    double origin_x[3];
    double origin_y[3];
    for (int axis = 0; axis < 3; ++axis) {
        origin_x[axis] = query[first_query * 3 + axis];
        origin_y[axis] = target[first_target * 3 + axis];
    }

    SupportEvaluation evaluation;
    evaluation.score = score_sum / normalization_length;
    int relaxation = 0;
    while (true) {
        evaluation.support_mask = 0;
        clear_TMSearchMoments(evaluation.moments);
        const double relaxed_cutoff = cutoff + 0.5 * relaxation;
        const double cutoff2 = relaxed_cutoff * relaxed_cutoff;
        for (int rank = 0; rank < matched_length; ++rank) {
            if (workspace.coordinates[rank] >= cutoff2) {
                continue;
            }
            evaluation.support_mask |= std::uint32_t{1} << rank;
            double x[3];
            double y[3];
            const Scalar* source = query
                + workspace.query_indices[rank] * 3;
            const Scalar* target_point = target
                + workspace.target_indices[rank] * 3;
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = source[axis];
                y[axis] = target_point[axis];
            }
            add_TMSearchMoment(
                evaluation.moments,
                x,
                y,
                origin_x,
                origin_y
            );
        }
        if (evaluation.moments.n >= 3 || matched_length <= 3) {
            break;
        }
        ++relaxation;
    }
    return evaluation;
}

bool loaded_correspondence_matches(
    const ShortPoseSearchWorkspace& loaded,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length
) {
    return loaded.matched_length == matched_length
        && loaded.query_mask == query_mask
        && loaded.target_mask == target_mask;
}

SupportEvaluation collect_loaded_support(
    ShortPoseSearchWorkspace& loaded,
    const double* distance2,
    int matched_length,
    double d0,
    double normalization_length,
    double cutoff,
    bool lazy_moments = false
) {
    SupportEvaluation evaluation{};
    int relaxation = 0;
    int support_size;
    while (true) {
        const double relaxed_cutoff = cutoff + 0.5 * relaxation;
        const double cutoff2 = relaxed_cutoff * relaxed_cutoff;
        if (relaxation == 0) {
            const double score_sum = loaded.score_support_kernel(
                distance2,
                matched_length,
                1.0 / (d0 * d0),
                cutoff2,
                evaluation.support_mask
            );
            evaluation.score = score_sum / normalization_length;
        } else {
            evaluation.support_mask = loaded.support_mask_kernel(
                distance2, matched_length, cutoff2
            );
        }
        support_size = __builtin_popcount(evaluation.support_mask);
        if (support_size >= 3 || matched_length <= 3) {
            break;
        }
        ++relaxation;
    }
    if (lazy_moments) {
        evaluation.moments.n = support_size;
        return evaluation;
    }
    evaluation.moments = gather_rank_moments(loaded, evaluation.support_mask);
    return evaluation;
}

SupportEvaluation evaluate_loaded_with_support(
    ShortPoseSearchWorkspace& loaded,
    const Pose& pose,
    double d0,
    double normalization_length,
    double cutoff,
    bool lazy_moments
) {
    double* distance2 = loaded.streams[12].data();
    loaded.candidate_distance_kernel(
        loaded.candidate_streams[0].data(),
        loaded.candidate_streams[1].data(),
        loaded.candidate_streams[2].data(),
        loaded.candidate_streams[3].data(),
        loaded.candidate_streams[4].data(),
        loaded.candidate_streams[5].data(),
        loaded.matched_length,
        pose,
        distance2
    );
    return collect_loaded_support(
        loaded, distance2, loaded.matched_length, d0, normalization_length,
        cutoff, lazy_moments
    );
}

PoseRefinementResult evaluate_loaded_pose(
    ShortPoseSearchWorkspace& loaded,
    const Pose& pose,
    double d0,
    double normalization_length
) {
    PoseRefinementResult result;
    result.pose = pose;
    double* distance2 = loaded.streams[12].data();
    loaded.candidate_distance_kernel(
        loaded.candidate_streams[0].data(),
        loaded.candidate_streams[1].data(),
        loaded.candidate_streams[2].data(),
        loaded.candidate_streams[3].data(),
        loaded.candidate_streams[4].data(),
        loaded.candidate_streams[5].data(),
        loaded.matched_length,
        pose,
        distance2
    );
    std::uint32_t unused_support = 0U;
    const double score_sum = loaded.score_support_kernel(
        distance2,
        loaded.matched_length,
        1.0 / (d0 * d0),
        0.0,
        unused_support
    );
    result.score = score_sum / normalization_length;
    return result;
}

}  // namespace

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
) {
    if (
        !(d0 > 0.0)
        || !std::isfinite(d0)
        || !(normalization_length > 0.0)
        || !std::isfinite(normalization_length)
    ) {
        throw std::invalid_argument("invalid fixed-pose TM evaluation");
    }
    ShortPoseSearchWorkspace& loaded = short_search_workspace(workspace);
    if (loaded_correspondence_matches(
            loaded, query_mask, target_mask, matched_length)) {
        return evaluate_loaded_pose(
            loaded, pose, d0, normalization_length
        );
    }
    prepare_correspondence_indices(
        query_length, target_length, query_mask, target_mask,
        matched_length, workspace
    );
    alignas(64) std::array<std::array<float, 32>, 6> coordinates{};
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + workspace.query_indices[rank] * 3;
        const Scalar* y = target + workspace.target_indices[rank] * 3;
        coordinates[0][rank] = x[0];
        coordinates[1][rank] = x[1];
        coordinates[2][rank] = x[2];
        coordinates[3][rank] = y[0];
        coordinates[4][rank] = y[1];
        coordinates[5][rank] = y[2];
    }
    alignas(64) std::array<double, 32> distance2{};
    loaded.candidate_distance_kernel(
        coordinates[0].data(),
        coordinates[1].data(),
        coordinates[2].data(),
        coordinates[3].data(),
        coordinates[4].data(),
        coordinates[5].data(),
        matched_length,
        pose,
        distance2.data()
    );
    std::uint32_t unused_support = 0U;
    const double score_sum = loaded.score_support_kernel(
        distance2.data(),
        matched_length,
        1.0 / (d0 * d0),
        0.0,
        unused_support
    );
    PoseRefinementResult result;
    result.pose = pose;
    result.score = score_sum / normalization_length;
    return result;
}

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
) {
    prepare_correspondence_indices(
        query_length, target_length, query_mask, target_mask,
        matched_length, workspace
    );
    double sse = 0.0;
    for (int rank = 0; rank < matched_length; ++rank) {
        const Scalar* x = query + workspace.query_indices[rank] * 3;
        const Scalar* y = target + workspace.target_indices[rank] * 3;
        sse += squared_residual(x, y, pose);
    }
    return std::sqrt(sse / matched_length);
}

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
    double* initial_score_out
) {
    if (
        !(d0 > 0.0)
        || !std::isfinite(d0)
        || !(normalization_length > 0.0)
        || !std::isfinite(normalization_length)
    ) {
        throw std::invalid_argument("invalid local TM pose refinement");
    }
    ShortPoseSearchWorkspace& loaded = short_search_workspace(workspace);
    const bool use_loaded = loaded_correspondence_matches(
        loaded, query_mask, target_mask, matched_length
    );
    if (!use_loaded) {
        prepare_correspondence_indices(
            query_length, target_length, query_mask, target_mask,
            matched_length, workspace
        );
    }
    const bool lazy_moments = use_loaded && workspace.reuse_gapless_buffers;

    // TM-short uses a narrow support policy tied to its scoring scale.  These
    // cutoffs are deliberately independent of the pose-to-correspondence DP
    // scale (alignment_d0), which is a different optimization layer.
    const double initial_cutoff = workspace.initial_support_cutoff;
    const double refinement_cutoff = workspace.refinement_support_cutoff;
    double origin_x[3];
    double origin_y[3];
    if (use_loaded) {
        for (int axis = 0; axis < 3; ++axis) {
            origin_x[axis] = loaded.streams[axis][0];
            origin_y[axis] = loaded.streams[3 + axis][0];
        }
    } else {
        const int query_first = workspace.query_indices.front();
        const int target_first = workspace.target_indices.front();
        for (int axis = 0; axis < 3; ++axis) {
            origin_x[axis] = query[query_first * 3 + axis];
            origin_y[axis] = target[target_first * 3 + axis];
        }
    }

    const auto evaluate_support = [&](const Pose& pose, double cutoff) {
        if (use_loaded) {
            return evaluate_loaded_with_support(
                loaded, pose, d0, normalization_length, cutoff,
                lazy_moments
            );
        }
        return evaluate_with_support(
            query, target, pose, d0, normalization_length, cutoff, workspace
        );
    };
    SupportEvaluation current = evaluate_support(parent_pose, initial_cutoff);
    if (initial_score_out != nullptr) {
        *initial_score_out = current.score;
    }

    PoseRefinementResult result;
    result.pose = parent_pose;
    result.score = current.score;

    constexpr int kMaximumLocalIterations = 20;
    for (int iteration = 0;
         iteration < kMaximumLocalIterations;
         ++iteration) {
        if (current.moments.n < 3 && matched_length > 3) break;
        ParentTransitionCache::Lookup parent_lookup =
            loaded.parent_transitions.lookup(current.support_mask);
        const ParentTransition* cached_parent = parent_lookup.value;
        Pose candidate_pose;
        SupportEvaluation candidate;
        if (cached_parent != nullptr) {
            if (!cached_parent->valid) break;
            candidate_pose = cached_parent->candidate_pose;
            candidate = cached_parent->candidate;
        } else {
            double translation[3]{};
            double rotation[3][3]{};
            if (lazy_moments) {
                current.moments = gather_rank_moments(loaded, current.support_mask);
            }
            const bool valid = KabschFromMoments(
                current.moments, origin_x, origin_y, translation, rotation
            );
            ParentTransition* transition = &loaded.parent_transitions.insert_at(
                current.support_mask, parent_lookup.slot
            );
            transition->valid = valid;
            if (!valid) break;
            tm_matrix_to_row_pose(translation, rotation, candidate_pose);
            candidate = evaluate_support(candidate_pose, refinement_cutoff);
            transition->candidate_pose = candidate_pose;
            transition->candidate = candidate;
        }
        if (candidate.score > result.score + kPoseScoreTolerance) {
            result.pose = candidate_pose;
            result.score = candidate.score;
        }
        const bool converged =
            candidate.support_mask == current.support_mask;
        current = candidate;
        if (converged) {
            break;
        }
    }
    return result;
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
