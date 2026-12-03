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

template <bool UseFitBank>
double TMscore_short_search_lte32(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    int minimum_fragment_length,
    ScaleOrder scale_order,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
) {
    ShortPoseSearchWorkspace& workspace =
        short_search_workspace(outer_workspace);
    RoundLocalFitBank* fit_bank = nullptr;
    if (UseFitBank) {
        fit_bank = &round_local_fit_bank(outer_workspace);
    }
    load_short_correspondence(
        query,
        target,
        query_length,
        target_length,
        query_mask,
        target_mask,
        matched_length,
        workspace
    );
    workspace.cache.reset(32);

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
    int scales[8];
    int scale_count = 0;
    const int minimum = std::min(minimum_fragment_length, matched_length);
    if (scale_order == ScaleOrder::CoarseToFine) {
        int width = matched_length;
        while (width > minimum) {
            scales[scale_count++] = width;
            width = std::max(minimum, width / 2);
        }
        if (scale_count == 0 || scales[scale_count - 1] != minimum) {
            scales[scale_count++] = minimum;
        }
    } else {
        int width = minimum;
        scales[scale_count++] = width;
        while (width < matched_length) {
            width = width > matched_length / 2
                ? matched_length
                : width * 2;
            scales[scale_count++] = width;
        }
    }

    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    double best_score = -1.0;
    std::uint32_t support = 0U;
    TMSearchMoments support_moments;
    std::size_t seed_serial = 0;

    const auto record_best = [&](double score) {
        if (score <= best_score) {
            return;
        }
        best_score = score;
        for (int row = 0; row < 3; ++row) {
            best_translation[row] = translation[row];
            for (int column = 0; column < 3; ++column) {
                best_rotation[row][column] = rotation[row][column];
            }
        }
    };

    const auto refine_seed = [&]() {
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
        ++seed_serial;

        for (int iteration = 0; iteration < 20; ++iteration) {
            const ShortTransitionCache::Lookup cache_lookup =
                workspace.cache.lookup(support);
            ShortSearchTransition* cached = cache_lookup.value;
            if (cached != nullptr && cached->last_seed == seed_serial) {
                break;
            }

            bool converged = false;
            if (cached != nullptr) {
                cached->last_seed = seed_serial;
                copy_short_pose(*cached, translation, rotation);
                score = cached->score;
                support_moments = cached->next_moments;
                converged = cached->next_support == support;
                if (!converged) {
                    support = cached->next_support;
                }
            } else {
                if (UseFitBank) {
                    const std::uint64_t key = fit_bank_key(
                        query_mask, target_mask, support
                    );
                    const RoundLocalFitBank::Lookup fit_lookup =
                        fit_bank->lookup(
                        key, DiagnosticFitMode::InternalSupportKabsch
                    );
                    const FitBankPose* cached_fit = fit_lookup.value;
                    if (cached_fit != nullptr) {
                        copy_fit_bank_pose(
                            *cached_fit, translation, rotation
                        );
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
                            make_fit_bank_pose(
                                translation, rotation, true
                            )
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
                converged = support == previous_support;
                ShortSearchTransition& transition =
                    workspace.cache.insert_at(
                        previous_support, cache_lookup.slot
                    );
                transition.next_support = support;
                transition.next_moments = support_moments;
                transition.score = score;
                transition.last_seed = seed_serial;
                save_short_pose(transition, translation, rotation);
            }
            record_best(score);
            if (converged) {
                break;
            }
        }
    };

    for (int scale_index = 0; scale_index < scale_count; ++scale_index) {
        const int fragment_length = scales[scale_index];
        const int last_start = matched_length - fragment_length;
        constexpr int step = 1;
        int start = 0;
        while (true) {
            const std::uint32_t fragment_rank_mask =
                fragment_length == 32
                ? ~std::uint32_t{0}
                : ((std::uint32_t{1} << fragment_length) - 1U) << start;
            const DiagnosticFitMode fragment_fit_mode =
                fragment_length == 2
                ? DiagnosticFitMode::FragmentTwoPoint
                : DiagnosticFitMode::FragmentKabschPrefix;
            bool valid_pose = true;
            std::uint64_t fragment_fit_key = 0;
            RoundLocalFitBank::Lookup fragment_fit_lookup;
            const FitBankPose* cached_fragment_fit = nullptr;
            if (UseFitBank) {
                fragment_fit_key = fit_bank_key(
                    query_mask, target_mask, fragment_rank_mask
                );
                fragment_fit_lookup = fit_bank->lookup(
                    fragment_fit_key, fragment_fit_mode
                );
                cached_fragment_fit = fragment_fit_lookup.value;
            }
            TMSearchMoments fragment_moments;
            if (cached_fragment_fit != nullptr) {
                copy_fit_bank_pose(
                    *cached_fragment_fit, translation, rotation
                );
                valid_pose = cached_fragment_fit->valid;
            } else if (fragment_length == 2) {
                const double x_first[3] = {
                    workspace.streams[0][start],
                    workspace.streams[1][start],
                    workspace.streams[2][start],
                };
                const double x_second[3] = {
                    workspace.streams[0][start + 1],
                    workspace.streams[1][start + 1],
                    workspace.streams[2][start + 1],
                };
                const double y_first[3] = {
                    workspace.streams[3][start],
                    workspace.streams[4][start],
                    workspace.streams[5][start],
                };
                const double y_second[3] = {
                    workspace.streams[3][start + 1],
                    workspace.streams[4][start + 1],
                    workspace.streams[5][start + 1],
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
                fragment_moments = subtract_TMSearchMoments(
                    workspace.prefix[start + fragment_length],
                    workspace.prefix[start]
                );
                KabschFromMoments(
                    fragment_moments,
                    origin_x,
                    origin_y,
                    translation,
                    rotation
                );
            }
            if (fit_bank != nullptr && cached_fragment_fit == nullptr) {
                fit_bank->insert_at(
                    fragment_fit_key,
                    fragment_fit_mode,
                    fragment_fit_lookup.slot,
                    make_fit_bank_pose(
                        translation, rotation, valid_pose
                    )
                );
            }
            if (valid_pose) {
                refine_seed();
            }
            if (start < last_start) {
                start += step;
                if (start > last_start) {
                    start = last_start;
                }
            } else {
                break;
            }
        }
    }
    return best_score;
}

}  // namespace

double search_fragment_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length,
    int minimum_fragment_length,
    ScaleOrder scale_order,
    double best_translation[3],
    double best_rotation[3][3],
    TMPoseWorkspace& outer_workspace
) {
    if (outer_workspace.use_fit_bank) {
        return TMscore_short_search_lte32<true>(
            query, target, query_length, target_length, query_mask, target_mask,
            matched_length, minimum_fragment_length, scale_order, best_translation, best_rotation,
            outer_workspace
        );
    }
    return TMscore_short_search_lte32<false>(
        query, target, query_length, target_length, query_mask, target_mask,
        matched_length, minimum_fragment_length, scale_order, best_translation, best_rotation,
        outer_workspace
    );
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
