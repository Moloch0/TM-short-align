#include "search.hpp"
#include "evaluate_search_pose.hpp"
#include "fit_bank.hpp"
#include <algorithm>
#include <cstdint>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

namespace {

using namespace tm_score::detail;

template <bool UseSupportFitBank>
double TMscore_short_full_only_lte32(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
) {
    ShortPoseSearchWorkspace& workspace =
        short_search_workspace(outer_workspace);
    RoundLocalFitBank* fit_bank = nullptr;
    if (UseSupportFitBank) {
        fit_bank = &round_local_fit_bank(outer_workspace);
    }
    load_short_full_correspondence(
        query,
        target,
        query_length,
        target_length,
        query_mask,
        target_mask,
        matched_length,
        workspace
    );

    const double origin_x[3] = {
        workspace.streams[0][0],
        workspace.streams[1][0],
        workspace.streams[2][0],
    };
    const double origin_y[3] = {
        workspace.streams[3][0],
        workspace.streams[4][0],
        workspace.streams[5][0],
    };
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    double best_score = -1.0;
    std::uint32_t support = 0U;
    TMSearchMoments support_moments;

    bool valid_pose = true;
    TMSearchMoments full_moments = workspace.full_moments;
    if (matched_length == 2) {
        const double x_first[3] = {
            workspace.streams[0][0],
            workspace.streams[1][0],
            workspace.streams[2][0],
        };
        const double x_second[3] = {
            workspace.streams[0][1],
            workspace.streams[1][1],
            workspace.streams[2][1],
        };
        const double y_first[3] = {
            workspace.streams[3][0],
            workspace.streams[4][0],
            workspace.streams[5][0],
        };
        const double y_second[3] = {
            workspace.streams[3][1],
            workspace.streams[4][1],
            workspace.streams[5][1],
        };
        valid_pose = TwoPointMidpointPose(
            x_first,
            x_second,
            y_first,
            y_second,
            translation,
            rotation
        );
    } else {
        KabschFromMoments(
            full_moments,
            origin_x,
            origin_y,
            translation,
            rotation
        );
    }
    if (!valid_pose) return best_score;

    const auto record_best = [&](double score) {
        if (score <= best_score) return;
        best_score = score;
        for (int row = 0; row < 3; ++row) {
            best_translation[row] = translation[row];
            for (int column = 0; column < 3; ++column) {
                best_rotation[row][column] = rotation[row][column];
            }
        }
    };

    double score = -1.0;
    evaluate_short_search_pose(
        workspace,
        matched_length,
        translation,
        rotation,
        outer_workspace.initial_support_cutoff,
        support,
        support_moments,
        score
    );
    record_best(score);

    std::array<std::uint32_t, 20> visited_supports{};
    int visited_count = 0;
    for (int iteration = 0; iteration < 20; ++iteration) {
        bool repeated = false;
        for (int index = 0; index < visited_count; ++index) {
            if (visited_supports[index] == support) {
                repeated = true;
                break;
            }
        }
        if (repeated) break;
        visited_supports[visited_count++] = support;

        if (UseSupportFitBank) {
            const std::uint64_t key = fit_bank_key(
                query_mask, target_mask, support
            );
            const RoundLocalFitBank::Lookup fit_lookup = fit_bank->lookup(
                key, DiagnosticFitMode::InternalSupportKabsch
            );
            const FitBankPose* cached_fit = fit_lookup.value;
            if (cached_fit != nullptr) {
                copy_fit_bank_pose(*cached_fit, translation, rotation);
            } else {
                KabschFromMoments(
                    support_moments,
                    origin_x,
                    origin_y,
                    translation,
                    rotation
                );
                fit_bank->insert_at(
                    key,
                    DiagnosticFitMode::InternalSupportKabsch,
                    fit_lookup.slot,
                    make_fit_bank_pose(translation, rotation, true)
                );
            }
        } else {
            KabschFromMoments(
                support_moments,
                origin_x,
                origin_y,
                translation,
                rotation
            );
        }

        const std::uint32_t previous_support = support;
        evaluate_short_search_pose(
            workspace,
            matched_length,
            translation,
            rotation,
            outer_workspace.refinement_support_cutoff,
            support,
            support_moments,
            score
        );
        record_best(score);
        if (support == previous_support) break;
    }
    return best_score;
}

}  // namespace

double search_full_seed(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
) {
    if (outer_workspace.use_fit_bank) {
        return TMscore_short_full_only_lte32<true>(
            query, target, query_length, target_length, query_mask, target_mask,
            matched_length, best_translation, best_rotation,
            outer_workspace
        );
    }
    return TMscore_short_full_only_lte32<false>(
        query, target, query_length, target_length, query_mask, target_mask,
        matched_length, best_translation, best_rotation,
        outer_workspace
    );
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
