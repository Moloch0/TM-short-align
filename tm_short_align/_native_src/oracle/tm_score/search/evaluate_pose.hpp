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

#include "support.hpp"
#include <cmath>
#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__GNUC__)
#define TMSCORE_RESTRICT __restrict__
#else
#define TMSCORE_RESTRICT
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

inline void compute_TMSearchSquaredDistances(
    const double * TMSCORE_RESTRICT x0,
    const double * TMSCORE_RESTRICT x1,
    const double * TMSCORE_RESTRICT x2,
    const double * TMSCORE_RESTRICT y0,
    const double * TMSCORE_RESTRICT y1,
    const double * TMSCORE_RESTRICT y2, int Lali,
    const double t[3], const double u[3][3],
    double * TMSCORE_RESTRICT distance2)
{
#if defined(__GNUC__)
    x0 = static_cast<const double *>(__builtin_assume_aligned(x0, 64));
    x1 = static_cast<const double *>(__builtin_assume_aligned(x1, 64));
    x2 = static_cast<const double *>(__builtin_assume_aligned(x2, 64));
    y0 = static_cast<const double *>(__builtin_assume_aligned(y0, 64));
    y1 = static_cast<const double *>(__builtin_assume_aligned(y1, 64));
    y2 = static_cast<const double *>(__builtin_assume_aligned(y2, 64));
    distance2 = static_cast<double *>(
        __builtin_assume_aligned(distance2, 64));
#endif
    const double t0 = t[0], t1 = t[1], t2 = t[2];
    const double u00 = u[0][0], u01 = u[0][1], u02 = u[0][2];
    const double u10 = u[1][0], u11 = u[1][1], u12 = u[1][2];
    const double u20 = u[2][0], u21 = u[2][1], u22 = u[2][2];
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vt0 = _mm256_set1_pd(t0);
    const __m256d vt1 = _mm256_set1_pd(t1);
    const __m256d vt2 = _mm256_set1_pd(t2);
    const __m256d vu00 = _mm256_set1_pd(u00);
    const __m256d vu01 = _mm256_set1_pd(u01);
    const __m256d vu02 = _mm256_set1_pd(u02);
    const __m256d vu10 = _mm256_set1_pd(u10);
    const __m256d vu11 = _mm256_set1_pd(u11);
    const __m256d vu12 = _mm256_set1_pd(u12);
    const __m256d vu20 = _mm256_set1_pd(u20);
    const __m256d vu21 = _mm256_set1_pd(u21);
    const __m256d vu22 = _mm256_set1_pd(u22);
    for (; i + 3 < Lali; i += 4)
    {
        const __m256d vx0 = _mm256_load_pd(x0 + i);
        const __m256d vx1 = _mm256_load_pd(x1 + i);
        const __m256d vx2 = _mm256_load_pd(x2 + i);
        const __m256d vy0 = _mm256_load_pd(y0 + i);
        const __m256d vy1 = _mm256_load_pd(y1 + i);
        const __m256d vy2 = _mm256_load_pd(y2 + i);
        __m256d vrx = _mm256_fmadd_pd(vu00, vx0, vt0);
        vrx = _mm256_fmadd_pd(vu01, vx1, vrx);
        vrx = _mm256_fmadd_pd(vu02, vx2, vrx);
        __m256d vry = _mm256_fmadd_pd(vu10, vx0, vt1);
        vry = _mm256_fmadd_pd(vu11, vx1, vry);
        vry = _mm256_fmadd_pd(vu12, vx2, vry);
        __m256d vrz = _mm256_fmadd_pd(vu20, vx0, vt2);
        vrz = _mm256_fmadd_pd(vu21, vx1, vrz);
        vrz = _mm256_fmadd_pd(vu22, vx2, vrz);
        const __m256d vdx = _mm256_sub_pd(vrx, vy0);
        const __m256d vdy = _mm256_sub_pd(vry, vy1);
        const __m256d vdz = _mm256_sub_pd(vrz, vy2);
        __m256d vd2 = _mm256_mul_pd(vdx, vdx);
        vd2 = _mm256_fmadd_pd(vdy, vdy, vd2);
        vd2 = _mm256_fmadd_pd(vdz, vdz, vd2);
        _mm256_store_pd(distance2 + i, vd2);
    }
#endif
    for (; i < Lali; i++)
    {
        const double xi0 = x0[i], xi1 = x1[i], xi2 = x2[i];
        const double rx = t0 + u00 * xi0 + u01 * xi1 + u02 * xi2;
        const double ry = t1 + u10 * xi0 + u11 * xi1 + u12 * xi2;
        const double rz = t2 + u20 * xi0 + u21 * xi1 + u22 * xi2;
        const double dx = rx - y0[i];
        const double dy = ry - y1[i];
        const double dz = rz - y2[i];
        distance2[i] = dx * dx + dy * dy + dz * dz;
    }
}

template <bool ScoreMethod8, bool CollectGDT>
inline int evaluate_TMSearchPoseSpecialized(
    const double * TMSCORE_RESTRICT x0,
    const double * TMSCORE_RESTRICT x1,
    const double * TMSCORE_RESTRICT x2,
    const double * TMSCORE_RESTRICT y0,
    const double * TMSCORE_RESTRICT y1,
    const double * TMSCORE_RESTRICT y2,
    const double * TMSCORE_RESTRICT xs0,
    const double * TMSCORE_RESTRICT xs1,
    const double * TMSCORE_RESTRICT xs2,
    const double * TMSCORE_RESTRICT ys0,
    const double * TMSCORE_RESTRICT ys1,
    const double * TMSCORE_RESTRICT ys2, int Lali,
    const double t[3], const double u[3][3], double d,
    double denominator, double score_d8, double d0,
    double * TMSCORE_RESTRICT distance2,
    TMSupportKey &support, TMSearchMoments &support_moments,
    double &score,
    double GDT_list_tmp[5], double *maxsub_tmp)
{
#if defined(__GNUC__)
    xs0 = static_cast<const double *>(__builtin_assume_aligned(xs0, 64));
    xs1 = static_cast<const double *>(__builtin_assume_aligned(xs1, 64));
    xs2 = static_cast<const double *>(__builtin_assume_aligned(xs2, 64));
    ys0 = static_cast<const double *>(__builtin_assume_aligned(ys0, 64));
    ys1 = static_cast<const double *>(__builtin_assume_aligned(ys1, 64));
    ys2 = static_cast<const double *>(__builtin_assume_aligned(ys2, 64));
    distance2 = static_cast<double *>(
        __builtin_assume_aligned(distance2, 64));
#endif
    double cutoff2 = d * d;
    const double d02 = d0 * d0;
    const double score_d8_cut = score_d8 * score_d8;
    int increment = 0;
    compute_TMSearchSquaredDistances(x0, x1, x2, y0, y1, y2, Lali,
        t, u, distance2);

    while (1)
    {
        const bool compute_metrics = increment == 0;
        support.clear();
        unsigned long long *support_data = support.data();
        clear_TMSearchMoments(support_moments);
        double score_sum = 0;
        if (CollectGDT && compute_metrics)
        {
            for (int i = 0; i < 5; i++) GDT_list_tmp[i] = 0;
            *maxsub_tmp = 0;
        }

        for (int i = 0; i < Lali; i++)
        {
            const double di = distance2[i];

            if (di < cutoff2)
            {
                support_data[i >> 6] |= 1ULL << (i & 63);
                const double xsi0 = xs0[i], xsi1 = xs1[i], xsi2 = xs2[i];
                const double ysi0 = ys0[i], ysi1 = ys1[i], ysi2 = ys2[i];
                support_moments.sx[0] += xsi0;
                support_moments.sx[1] += xsi1;
                support_moments.sx[2] += xsi2;
                support_moments.sy[0] += ysi0;
                support_moments.sy[1] += ysi1;
                support_moments.sy[2] += ysi2;
                support_moments.sxy[0][0] += xsi0 * ysi0;
                support_moments.sxy[0][1] += xsi0 * ysi1;
                support_moments.sxy[0][2] += xsi0 * ysi2;
                support_moments.sxy[1][0] += xsi1 * ysi0;
                support_moments.sxy[1][1] += xsi1 * ysi1;
                support_moments.sxy[1][2] += xsi1 * ysi2;
                support_moments.sxy[2][0] += xsi2 * ysi0;
                support_moments.sxy[2][1] += xsi2 * ysi1;
                support_moments.sxy[2][2] += xsi2 * ysi2;
                support_moments.n++;
            }
            if (compute_metrics && ScoreMethod8)
            {
                if (di <= score_d8_cut) score_sum += 1 / (1 + di / d02);
            }
            else if (compute_metrics) score_sum += 1 / (1 + di / d02);

            if (CollectGDT && compute_metrics && di < 64)
            {
                GDT_list_tmp[4] += 1;
                if (di < 16)
                {
                    GDT_list_tmp[3] += 1;
                    if (di < 12.25)
                    {
                        *maxsub_tmp += 1 / (1 + di / 12.25);
                        if (di < 4)
                        {
                            GDT_list_tmp[2] += 1;
                            if (di < 1)
                            {
                                GDT_list_tmp[1] += 1;
                                if (di < 0.25) GDT_list_tmp[0] += 1;
                            }
                        }
                    }
                }
            }
        }
        if (compute_metrics) score = score_sum / denominator;
        if (support_moments.n < 3 && Lali > 3)
        {
            increment++;
            const double relaxed_d = d + increment * 0.5;
            cutoff2 = relaxed_d * relaxed_d;
        }
        else break;
    }
    return support_moments.n;
}

inline int evaluate_TMSearchPose(
    const double * TMSCORE_RESTRICT x0,
    const double * TMSCORE_RESTRICT x1,
    const double * TMSCORE_RESTRICT x2,
    const double * TMSCORE_RESTRICT y0,
    const double * TMSCORE_RESTRICT y1,
    const double * TMSCORE_RESTRICT y2,
    const double * TMSCORE_RESTRICT xs0,
    const double * TMSCORE_RESTRICT xs1,
    const double * TMSCORE_RESTRICT xs2,
    const double * TMSCORE_RESTRICT ys0,
    const double * TMSCORE_RESTRICT ys1,
    const double * TMSCORE_RESTRICT ys2, int Lali,
    const double t[3], const double u[3][3], double d,
    int score_sum_method, double denominator, double score_d8, double d0,
    double * TMSCORE_RESTRICT distance2,
    TMSupportKey &support, TMSearchMoments &support_moments,
    double &score, double GDT_list_tmp[5], double *maxsub_tmp,
    bool collect_gdt)
{
    if (score_sum_method == 8)
    {
        if (collect_gdt)
            return evaluate_TMSearchPoseSpecialized<true, true>(x0, x1, x2,
                y0, y1, y2, xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u, d,
                denominator, score_d8, d0, distance2, support,
                support_moments, score, GDT_list_tmp, maxsub_tmp);
        return evaluate_TMSearchPoseSpecialized<true, false>(x0, x1, x2,
            y0, y1, y2, xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u, d,
            denominator, score_d8, d0, distance2, support,
            support_moments, score, GDT_list_tmp, maxsub_tmp);
    }
    if (collect_gdt)
        return evaluate_TMSearchPoseSpecialized<false, true>(x0, x1, x2,
            y0, y1, y2, xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u, d,
            denominator, score_d8, d0, distance2, support,
            support_moments, score, GDT_list_tmp, maxsub_tmp);
    return evaluate_TMSearchPoseSpecialized<false, false>(x0, x1, x2,
        y0, y1, y2, xs0, xs1, xs2, ys0, ys1, ys2, Lali, t, u, d,
        denominator, score_d8, d0, distance2, support,
        support_moments, score, GDT_list_tmp, maxsub_tmp);
}

inline void update_TMSearchMetrics(const double GDT_list_tmp[5], double maxsub_tmp,
    double GDT_list[5], double *maxsub)
{
    if (GDT_list == NULL || maxsub == NULL) return;
    if (maxsub_tmp > *maxsub) *maxsub = maxsub_tmp;
    for (int i = 0; i < 5; i++)
        if (GDT_list_tmp[i] > GDT_list[i]) GDT_list[i] = GDT_list_tmp[i];
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg

#undef TMSCORE_RESTRICT
