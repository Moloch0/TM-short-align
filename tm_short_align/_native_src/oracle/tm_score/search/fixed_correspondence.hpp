/* TM-score: superposition of two protein structures by assuming
 * correspondence between residues with the same residue number and identify
 * the best superposition with the highest TM-score. Please report issues
 * to zhanglab@zhanggroup.org
 *
 * References to cite:
 * Y Zhang, J Skolnick. Proteins, 57:702-10 (2004)
 *
 * DISCLAIMER:
 *  Permission to use, copy, modify, and distribute the Software for any
 *  purpose, with or without fee, is hereby granted, provided that the
 *  notices on the head, the reference information, and this copyright
 *  notice appear in all copies or substantial portions of the Software.
 *  It is provided "as is" without express or implied warranty.
 */

#pragma once

#include "aligned_allocator.hpp"
#include "evaluate_pose.hpp"
#include "seed_poses.hpp"
#include <cstddef>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

struct TMSearchDiagnostics
{
    int winning_seed_length;
    int winning_seed_start;
    int winning_seed_end;
    int winning_refinement_iteration;
    int winning_support_size;
    int seed_count;
    int transition_evaluations;
    int cross_seed_cache_hits;
    int same_seed_cycle_hits;

    TMSearchDiagnostics()
        : winning_seed_length(-1), winning_seed_start(-1),
          winning_seed_end(-1), winning_refinement_iteration(-1),
          winning_support_size(0), seed_count(0),
          transition_evaluations(0), cross_seed_cache_hits(0),
          same_seed_cycle_hits(0)
    {
    }
};

inline double TMscore8_search_moments(double **xtm, double **ytm, int Lali,
    double t0[3], double u0[3][3], int simplify_step, int score_sum_method,
    double *Rcomm, double local_d0_search, double denominator,
    double score_d8, double d0, int minimum_fragment_length,
    double GDT_list[5], double *maxsub,
    bool collect_gdt_in_refinement,
    TMSearchDiagnostics *diagnostics = NULL,
    TMScaleOrder scale_order = TMScaleOrder::CoarseToFine,
    TMScaleStride scale_stride = TMScaleStride::One,
    int maximum_scale_count = 0,
    double initial_cutoff_override = -1.0,
    double refinement_cutoff_override = -1.0,
    int max_refinement_iterations = 20,
    TMSeedPoseInit seed_pose_init = TMSeedPoseInit::Kabsch)
{
    const int n_it = max_refinement_iterations;
    const double initial_cutoff = initial_cutoff_override > 0.0
        ? initial_cutoff_override
        : local_d0_search - 1.0;
    const double refinement_cutoff = refinement_cutoff_override > 0.0
        ? refinement_cutoff_override
        : local_d0_search + 1.0;
    int i;
    const std::vector<int> scales = make_TMScaleSchedule(
        Lali, minimum_fragment_length, scale_order, maximum_scale_count);

    double origin_x[3], origin_y[3];
    for (int axis = 0; axis < 3; axis++)
    {
        origin_x[axis] = xtm[0][axis];
        origin_y[axis] = ytm[0][axis];
    }
    const std::size_t coordinate_stride = (std::size_t(Lali) + 7) & ~std::size_t(7);
    std::vector<double, TMAlignedAllocator<double, 64> >
        coordinates(13 * coordinate_stride);
    double *x0 = &coordinates[0];
    double *x1 = x0 + coordinate_stride;
    double *x2 = x1 + coordinate_stride;
    double *y0 = x2 + coordinate_stride;
    double *y1 = y0 + coordinate_stride;
    double *y2 = y1 + coordinate_stride;
    double *xs0 = y2 + coordinate_stride;
    double *xs1 = xs0 + coordinate_stride;
    double *xs2 = xs1 + coordinate_stride;
    double *ys0 = xs2 + coordinate_stride;
    double *ys1 = ys0 + coordinate_stride;
    double *ys2 = ys1 + coordinate_stride;
    double *distance2 = ys2 + coordinate_stride;
    for (i = 0; i < Lali; i++)
    {
        x0[i] = xtm[i][0];
        x1[i] = xtm[i][1];
        x2[i] = xtm[i][2];
        y0[i] = ytm[i][0];
        y1[i] = ytm[i][1];
        y2[i] = ytm[i][2];
        xs0[i] = x0[i] - origin_x[0];
        xs1[i] = x1[i] - origin_x[1];
        xs2[i] = x2[i] - origin_x[2];
        ys0[i] = y0[i] - origin_y[0];
        ys1[i] = y1[i] - origin_y[1];
        ys2[i] = y2[i] - origin_y[2];
    }
    std::vector<TMSearchMoments, TMAlignedAllocator<TMSearchMoments, 64> >
        prefix(Lali + 1);
    clear_TMSearchMoments(prefix[0]);
    for (i = 0; i < Lali; i++)
    {
        prefix[i + 1] = prefix[i];
        add_TMSearchMoment(prefix[i + 1], xtm[i], ytm[i], origin_x, origin_y);
    }

    double score_max = -1;
    const std::size_t support_words = (Lali + 63) / 64;
    TMSupportKey support(support_words);
    TMSupportKey previous_support(support_words);
    std::unordered_map<TMSupportKey, TMSearchTransition,
        TMSupportHash> transition_cache;
    transition_cache.reserve(Lali * 8);
    std::size_t seed_serial = 0;
    TMSearchMoments support_moments;
    double t[3], u[3][3];
    double GDT_list_tmp[5] = {0, 0, 0, 0, 0};
    double maxsub_tmp = 0;

    const auto refine_seed = [&](int seed_length, int seed_start,
                                 int seed_end)
    {
        if (simplify_step != 1) *Rcomm = 0;

        double score;
        evaluate_TMSearchPose(x0, x1, x2, y0, y1, y2,
            xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u,
            initial_cutoff, score_sum_method, denominator, score_d8,
            d0, distance2, support, support_moments, score,
            GDT_list_tmp, &maxsub_tmp, GDT_list != NULL);
        if (score > score_max)
        {
            score_max = score;
            for (int k = 0; k < 3; k++)
            {
                t0[k] = t[k];
                for (int j = 0; j < 3; j++) u0[k][j] = u[k][j];
            }
            if (diagnostics != NULL)
            {
                diagnostics->winning_seed_length = seed_length;
                diagnostics->winning_seed_start = seed_start;
                diagnostics->winning_seed_end = seed_end;
                diagnostics->winning_refinement_iteration = 0;
                diagnostics->winning_support_size = support_moments.n;
            }
        }
        update_TMSearchMetrics(GDT_list_tmp, maxsub_tmp, GDT_list, maxsub);

        seed_serial++;
        if (diagnostics != NULL) diagnostics->seed_count++;
        for (int it = 0; it < n_it; it++)
        {
            const bool collect_gdt =
                GDT_list != NULL && collect_gdt_in_refinement;
            std::unordered_map<TMSupportKey, TMSearchTransition,
                TMSupportHash>::iterator cached = transition_cache.find(support);
            if (cached != transition_cache.end() &&
                cached->second.last_seed == seed_serial)
            {
                if (diagnostics != NULL) diagnostics->same_seed_cycle_hits++;
                break;
            }

            bool converged;
            if (cached != transition_cache.end())
            {
                if (diagnostics != NULL) diagnostics->cross_seed_cache_hits++;
                TMSearchTransition &transition = cached->second;
                transition.last_seed = seed_serial;
                copy_TMSearchPose(transition, t, u);
                score = transition.score;
                support_moments = transition.next_moments;
                converged = transition.next_support == support;
                if (!converged) support = transition.next_support;
                if (collect_gdt)
                {
                    for (int k = 0; k < 5; k++)
                        GDT_list_tmp[k] = transition.GDT_list[k];
                    maxsub_tmp = transition.maxsub;
                }
            }
            else
            {
                KabschFromMoments(support_moments, origin_x, origin_y, t, u);
                previous_support.swap(support);
                evaluate_TMSearchPose(x0, x1, x2, y0, y1, y2,
                    xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u,
                    refinement_cutoff, score_sum_method, denominator,
                    score_d8, d0, distance2, support,
                    support_moments, score, GDT_list_tmp, &maxsub_tmp,
                    collect_gdt);
                if (diagnostics != NULL) diagnostics->transition_evaluations++;
                converged = support == previous_support;

                std::pair<std::unordered_map<TMSupportKey, TMSearchTransition,
                    TMSupportHash>::iterator, bool> inserted =
                    transition_cache.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(previous_support),
                        std::forward_as_tuple());
                TMSearchTransition &transition = inserted.first->second;
                transition.next_support = support;
                transition.next_moments = support_moments;
                transition.score = score;
                transition.maxsub = collect_gdt ? maxsub_tmp : 0;
                transition.last_seed = seed_serial;
                save_TMSearchPose(transition, t, u);
                for (int k = 0; k < 5; k++)
                    transition.GDT_list[k] = collect_gdt
                        ? GDT_list_tmp[k] : 0;
            }
            if (score > score_max)
            {
                score_max = score;
                for (int k = 0; k < 3; k++)
                {
                    t0[k] = t[k];
                    for (int j = 0; j < 3; j++) u0[k][j] = u[k][j];
                }
                if (diagnostics != NULL)
                {
                    diagnostics->winning_seed_length = seed_length;
                    diagnostics->winning_seed_start = seed_start;
                    diagnostics->winning_seed_end = seed_end;
                    diagnostics->winning_refinement_iteration = it + 1;
                    diagnostics->winning_support_size = support_moments.n;
                }
            }
            if (collect_gdt)
                update_TMSearchMetrics(GDT_list_tmp, maxsub_tmp,
                    GDT_list, maxsub);
            if (converged) break;
        }
    };

    for (std::size_t scale_index = 0; scale_index < scales.size(); scale_index++)
    {
        const int L_frag = scales[scale_index];
        const int iL_max = Lali - L_frag;
        const int step = TMScaleWindowStep(
            L_frag, simplify_step, scale_stride);
        i = 0;
        while (1)
        {
            bool valid_pose = true;
            if (L_frag == 2)
            {
                valid_pose = TwoPointMidpointPose(xtm[i], xtm[i + 1],
                    ytm[i], ytm[i + 1], t, u);
            }
            else if (seed_pose_init == TMSeedPoseInit::Pca)
            {
                valid_pose = TMSequencePcaPose(
                    xtm, ytm, i, L_frag, t, u);
            }
            else
            {
                const TMSearchMoments fragment_moments =
                    subtract_TMSearchMoments(prefix[i + L_frag], prefix[i]);
                KabschFromMoments(fragment_moments, origin_x, origin_y, t, u);
            }
            if (valid_pose) refine_seed(L_frag, i, i + L_frag - 1);
            if (i < iL_max)
            {
                i += step;
                if (i > iL_max) i = iL_max;
            }
            else break;
        }
    }
    return score_max;
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
