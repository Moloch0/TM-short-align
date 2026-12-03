#pragma once

#include "workspace.hpp"
#include "../search/support.hpp"
#include <cmath>
#include <cstddef>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#define PEPCLUST_TM_X86 1
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 5
#pragma GCC push_options
#pragma GCC target("avx2")
#define __AVX__ 1
#define __AVX2__ 1
#endif
#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 5
#undef __AVX2__
#undef __AVX__
#pragma GCC pop_options
#endif
#else
#define PEPCLUST_TM_X86 0
#endif

#if PEPCLUST_TM_X86 && (defined(__GNUC__) || defined(__clang__))
#define PEPCLUST_TM_TARGET_AVX2 __attribute__((target("avx2")))
#define PEPCLUST_TM_RUNTIME_AVX2 1
#else
#define PEPCLUST_TM_TARGET_AVX2
#define PEPCLUST_TM_RUNTIME_AVX2 0
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace batch_detail {

using namespace detail;

inline void compute_distances4_scalar(Batch4Workspace& workspace, int length,
                               const double t[4][3],
                               const double u[4][3][3]) {
    const double* x0 = workspace.stream(0); const double* x1 = workspace.stream(1);
    const double* x2 = workspace.stream(2); const double* y0 = workspace.stream(3);
    const double* y1 = workspace.stream(4); const double* y2 = workspace.stream(5);
    double* d2 = workspace.stream(12);
    for (int residue = 0; residue < length; ++residue) {
        for (int lane = 0; lane < 4; ++lane) {
            const std::size_t off = static_cast<std::size_t>(residue) * 4 + lane;
            const double ax = x0[off], ay = x1[off], az = x2[off];
            const double dx = t[lane][0] + u[lane][0][0] * ax +
                u[lane][0][1] * ay + u[lane][0][2] * az - y0[off];
            const double dy = t[lane][1] + u[lane][1][0] * ax +
                u[lane][1][1] * ay + u[lane][1][2] * az - y1[off];
            const double dz = t[lane][2] + u[lane][2][0] * ax +
                u[lane][2][1] * ay + u[lane][2][2] * az - y2[off];
            d2[off] = dx * dx + dy * dy + dz * dz;
        }
    }
}

#if PEPCLUST_TM_RUNTIME_AVX2
PEPCLUST_TM_TARGET_AVX2
inline void compute_distances4_avx2(Batch4Workspace& workspace, int length,
                             const double t[4][3],
                             const double u[4][3][3]) {
    const double* x0 = workspace.stream(0); const double* x1 = workspace.stream(1);
    const double* x2 = workspace.stream(2); const double* y0 = workspace.stream(3);
    const double* y1 = workspace.stream(4); const double* y2 = workspace.stream(5);
    double* d2 = workspace.stream(12);
    const __m256d t0 = _mm256_set_pd(t[3][0], t[2][0], t[1][0], t[0][0]);
    const __m256d t1 = _mm256_set_pd(t[3][1], t[2][1], t[1][1], t[0][1]);
    const __m256d t2 = _mm256_set_pd(t[3][2], t[2][2], t[1][2], t[0][2]);
    __m256d uv[3][3];
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            uv[row][col] = _mm256_set_pd(u[3][row][col], u[2][row][col],
                                         u[1][row][col], u[0][row][col]);
    for (int residue = 0; residue < length; ++residue) {
        const std::size_t off = static_cast<std::size_t>(residue) * 4;
        const __m256d ax = _mm256_load_pd(x0 + off);
        const __m256d ay = _mm256_load_pd(x1 + off);
        const __m256d az = _mm256_load_pd(x2 + off);
        __m256d rx = _mm256_add_pd(t0, _mm256_mul_pd(uv[0][0], ax));
        rx = _mm256_add_pd(rx, _mm256_mul_pd(uv[0][1], ay));
        rx = _mm256_add_pd(rx, _mm256_mul_pd(uv[0][2], az));
        __m256d ry = _mm256_add_pd(t1, _mm256_mul_pd(uv[1][0], ax));
        ry = _mm256_add_pd(ry, _mm256_mul_pd(uv[1][1], ay));
        ry = _mm256_add_pd(ry, _mm256_mul_pd(uv[1][2], az));
        __m256d rz = _mm256_add_pd(t2, _mm256_mul_pd(uv[2][0], ax));
        rz = _mm256_add_pd(rz, _mm256_mul_pd(uv[2][1], ay));
        rz = _mm256_add_pd(rz, _mm256_mul_pd(uv[2][2], az));
        const __m256d dx = _mm256_sub_pd(rx, _mm256_load_pd(y0 + off));
        const __m256d dy = _mm256_sub_pd(ry, _mm256_load_pd(y1 + off));
        const __m256d dz = _mm256_sub_pd(rz, _mm256_load_pd(y2 + off));
        __m256d value = _mm256_mul_pd(dx, dx);
        value = _mm256_add_pd(value, _mm256_mul_pd(dy, dy));
        value = _mm256_add_pd(value, _mm256_mul_pd(dz, dz));
        _mm256_store_pd(d2 + off, value);
    }
}
#endif

inline bool runtime_has_avx2_fma() {
#if PEPCLUST_TM_RUNTIME_AVX2
    static const bool supported = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return supported;
#else
    return false;
#endif
}

inline void compute_distances4(Batch4Workspace& workspace, int length,
                        const double t[4][3], const double u[4][3][3]) {
#if PEPCLUST_TM_RUNTIME_AVX2
    if (runtime_has_avx2_fma()) {
        compute_distances4_avx2(workspace, length, t, u);
        return;
    }
#endif
    compute_distances4_scalar(workspace, length, t, u);
}

inline void evaluate_lane(Batch4Workspace& workspace, int lane, int length,
                   double cutoff, double d0, TMSupportKey& support,
                   TMSearchMoments& moments, double& score) {
    const double* xs0 = workspace.stream(6); const double* xs1 = workspace.stream(7);
    const double* xs2 = workspace.stream(8); const double* ys0 = workspace.stream(9);
    const double* ys1 = workspace.stream(10); const double* ys2 = workspace.stream(11);
    const double* d2 = workspace.stream(12);
    double cutoff2 = cutoff * cutoff;
    const double inv_d02 = 1.0 / (d0 * d0);
    bool score_pending = true;
    for (int relax = 0;; ++relax) {
        support.clear();
        clear_TMSearchMoments(moments);
        double sum = 0.0;
        for (int residue = 0; residue < length; ++residue) {
            const std::size_t off = static_cast<std::size_t>(residue) * 4 + lane;
            const double value = d2[off];
            if (score_pending) sum += 1.0 / (1.0 + value * inv_d02);
            if (value < cutoff2) {
                support[residue >> 6] |= 1ULL << (residue & 63);
                const double ax = xs0[off], ay = xs1[off], az = xs2[off];
                const double bx = ys0[off], by = ys1[off], bz = ys2[off];
                moments.sx[0] += ax; moments.sx[1] += ay; moments.sx[2] += az;
                moments.sy[0] += bx; moments.sy[1] += by; moments.sy[2] += bz;
                moments.sxy[0][0] += ax * bx; moments.sxy[0][1] += ax * by; moments.sxy[0][2] += ax * bz;
                moments.sxy[1][0] += ay * bx; moments.sxy[1][1] += ay * by; moments.sxy[1][2] += ay * bz;
                moments.sxy[2][0] += az * bx; moments.sxy[2][1] += az * by; moments.sxy[2][2] += az * bz;
                ++moments.n;
            }
        }
        if (score_pending) { score = sum / length; score_pending = false; }
        if (moments.n >= 3 || length <= 3) break;
        const double relaxed = cutoff + (relax + 1) * 0.5;
        cutoff2 = relaxed * relaxed;
    }
}

#if PEPCLUST_TM_RUNTIME_AVX2
PEPCLUST_TM_TARGET_AVX2
inline void evaluate4_avx2(Batch4Workspace& workspace, int length, int lane_mask,
                    double cutoff, double d0, bool score_method8,
                    double score_d8, TMSupportKey support[4],
                    TMSearchMoments moments[4], double score[4]) {
    const double* xs0 = workspace.stream(6); const double* xs1 = workspace.stream(7);
    const double* xs2 = workspace.stream(8); const double* ys0 = workspace.stream(9);
    const double* ys1 = workspace.stream(10); const double* ys2 = workspace.stream(11);
    const double* d2 = workspace.stream(12);
    double cutoff2[4] = {cutoff * cutoff, cutoff * cutoff,
                         cutoff * cutoff, cutoff * cutoff};
    int relax_count[4] = {0, 0, 0, 0};
    int pending = lane_mask;
    bool first_pass = true;
    __m256d score_sum = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d inv_d02 = _mm256_set1_pd(1.0 / (d0 * d0));
    const __m256d d8 = _mm256_set1_pd(score_d8 * score_d8);

    while (pending != 0) {
        for (int lane = 0; lane < 4; ++lane) {
            if (!(pending & (1 << lane))) continue;
            support[lane].clear();
            clear_TMSearchMoments(moments[lane]);
        }
        const __m256d vcutoff = _mm256_set_pd(
            cutoff2[3], cutoff2[2], cutoff2[1], cutoff2[0]);
        const __m256d vpending = _mm256_castsi256_pd(_mm256_set_epi64x(
            (pending & 8) ? -1LL : 0LL, (pending & 4) ? -1LL : 0LL,
            (pending & 2) ? -1LL : 0LL, (pending & 1) ? -1LL : 0LL));
        for (int residue = 0; residue < length; ++residue) {
            const std::size_t off = static_cast<std::size_t>(residue) * 4;
            const __m256d value = _mm256_load_pd(d2 + off);
            if (first_pass) {
                __m256d contribution = _mm256_div_pd(
                    one, _mm256_add_pd(one, _mm256_mul_pd(value, inv_d02)));
                if (score_method8) {
                    contribution = _mm256_and_pd(
                        contribution, _mm256_cmp_pd(value, d8, _CMP_LE_OQ));
                }
                contribution = _mm256_and_pd(contribution, vpending);
                score_sum = _mm256_add_pd(score_sum, contribution);
            }
            int selected = _mm256_movemask_pd(_mm256_and_pd(
                _mm256_cmp_pd(value, vcutoff, _CMP_LT_OQ), vpending));
            while (selected != 0) {
#if defined(__GNUC__) || defined(__clang__)
                const int lane = __builtin_ctz(
                    static_cast<unsigned int>(selected)
                );
#else
                int lane = 0;
                while ((selected & (1 << lane)) == 0) ++lane;
#endif
                selected &= selected - 1;
                support[lane][residue >> 6] |= 1ULL << (residue & 63);
                const std::size_t item = off + lane;
                const double ax = xs0[item], ay = xs1[item], az = xs2[item];
                const double bx = ys0[item], by = ys1[item], bz = ys2[item];
                moments[lane].sx[0] += ax; moments[lane].sx[1] += ay; moments[lane].sx[2] += az;
                moments[lane].sy[0] += bx; moments[lane].sy[1] += by; moments[lane].sy[2] += bz;
                moments[lane].sxy[0][0] += ax * bx; moments[lane].sxy[0][1] += ax * by; moments[lane].sxy[0][2] += ax * bz;
                moments[lane].sxy[1][0] += ay * bx; moments[lane].sxy[1][1] += ay * by; moments[lane].sxy[1][2] += ay * bz;
                moments[lane].sxy[2][0] += az * bx; moments[lane].sxy[2][1] += az * by; moments[lane].sxy[2][2] += az * bz;
                ++moments[lane].n;
            }
        }
        if (first_pass) {
            double sums[4];
            _mm256_storeu_pd(sums, score_sum);
            for (int lane = 0; lane < 4; ++lane)
                if (lane_mask & (1 << lane)) score[lane] = sums[lane] / length;
            first_pass = false;
        }
        int retry = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if (!(pending & (1 << lane))) continue;
            if (moments[lane].n < 3 && length > 3) {
                ++relax_count[lane];
                const double relaxed = cutoff + relax_count[lane] * 0.5;
                cutoff2[lane] = relaxed * relaxed;
                retry |= 1 << lane;
            }
        }
        pending = retry;
    }
}
#endif

inline void evaluate4(Batch4Workspace& workspace, int length, int lane_mask,
               double cutoff, double d0, bool score_method8,
               double score_d8, TMSupportKey support[4],
               TMSearchMoments moments[4], double score[4]) {
#if PEPCLUST_TM_RUNTIME_AVX2
    if (runtime_has_avx2_fma()) {
        evaluate4_avx2(workspace, length, lane_mask, cutoff, d0,
                       score_method8, score_d8, support, moments, score);
        return;
    }
#endif
    for (int lane = 0; lane < 4; ++lane) {
        if (!(lane_mask & (1 << lane))) continue;
        evaluate_lane(workspace, lane, length, cutoff, d0,
                      support[lane], moments[lane], score[lane]);
        if (score_method8) {
            const double* d2 = workspace.stream(12);
            const double cutoff2 = score_d8 * score_d8;
            const double inv_d02 = 1.0 / (d0 * d0);
            double sum = 0.0;
            for (int residue = 0; residue < length; ++residue) {
                const double value = d2[static_cast<std::size_t>(residue) * 4 + lane];
                if (value <= cutoff2) sum += 1.0 / (1.0 + value * inv_d02);
            }
            score[lane] = sum / length;
        }
    }
}

}  // namespace batch_detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg

#undef PEPCLUST_TM_TARGET_AVX2
#undef PEPCLUST_TM_RUNTIME_AVX2
#undef PEPCLUST_TM_X86
