#include "distance_kernels.hpp"
#include "settings.hpp"
#include "../../../tm_score/search/evaluate_pose.hpp"

#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

enum class PoseKernelIsa : std::uint8_t {
    Automatic,
    Scalar,
    Avx2,
    Avx512,
};

static PoseKernelIsa requested_pose_kernel_isa() {
    static const PoseKernelIsa isa = []() {
        const char* value = std::getenv("PEPCLUST_TM_SHORT_POSE_ISA");
        if (value == nullptr) return PoseKernelIsa::Automatic;
        if (std::strcmp(value, "scalar") == 0) return PoseKernelIsa::Scalar;
        if (std::strcmp(value, "avx2") == 0) return PoseKernelIsa::Avx2;
        if (std::strcmp(value, "avx512") == 0) return PoseKernelIsa::Avx512;
        return PoseKernelIsa::Automatic;
    }();
    return isa;
}

static void compute_short_distances_default(
    const double* x0,
    const double* x1,
    const double* x2,
    const double* y0,
    const double* y1,
    const double* y2,
    int length,
    const double translation[3],
    const double rotation[3][3],
    double* distance2
) {
    tm_score::detail::compute_TMSearchSquaredDistances(
        x0, x1, x2, y0, y1, y2, length,
        translation, rotation, distance2
    );
}

#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,no-fma")))
static void compute_short_distances_avx2(
    const double* x0,
    const double* x1,
    const double* x2,
    const double* y0,
    const double* y1,
    const double* y2,
    int length,
    const double translation[3],
    const double rotation[3][3],
    double* distance2
) {
    const __m256d vt0 = _mm256_set1_pd(translation[0]);
    const __m256d vt1 = _mm256_set1_pd(translation[1]);
    const __m256d vt2 = _mm256_set1_pd(translation[2]);
    const __m256d vu00 = _mm256_set1_pd(rotation[0][0]);
    const __m256d vu01 = _mm256_set1_pd(rotation[0][1]);
    const __m256d vu02 = _mm256_set1_pd(rotation[0][2]);
    const __m256d vu10 = _mm256_set1_pd(rotation[1][0]);
    const __m256d vu11 = _mm256_set1_pd(rotation[1][1]);
    const __m256d vu12 = _mm256_set1_pd(rotation[1][2]);
    const __m256d vu20 = _mm256_set1_pd(rotation[2][0]);
    const __m256d vu21 = _mm256_set1_pd(rotation[2][1]);
    const __m256d vu22 = _mm256_set1_pd(rotation[2][2]);
    int rank = 0;
    for (; rank + 3 < length; rank += 4) {
        const __m256d vx0 = _mm256_load_pd(x0 + rank);
        const __m256d vx1 = _mm256_load_pd(x1 + rank);
        const __m256d vx2 = _mm256_load_pd(x2 + rank);
        __m256d rx = _mm256_add_pd(
            vt0, _mm256_mul_pd(vu00, vx0)
        );
        rx = _mm256_add_pd(rx, _mm256_mul_pd(vu01, vx1));
        rx = _mm256_add_pd(rx, _mm256_mul_pd(vu02, vx2));
        __m256d ry = _mm256_add_pd(
            vt1, _mm256_mul_pd(vu10, vx0)
        );
        ry = _mm256_add_pd(ry, _mm256_mul_pd(vu11, vx1));
        ry = _mm256_add_pd(ry, _mm256_mul_pd(vu12, vx2));
        __m256d rz = _mm256_add_pd(
            vt2, _mm256_mul_pd(vu20, vx0)
        );
        rz = _mm256_add_pd(rz, _mm256_mul_pd(vu21, vx1));
        rz = _mm256_add_pd(rz, _mm256_mul_pd(vu22, vx2));
        const __m256d dx = _mm256_sub_pd(
            rx, _mm256_load_pd(y0 + rank)
        );
        const __m256d dy = _mm256_sub_pd(
            ry, _mm256_load_pd(y1 + rank)
        );
        const __m256d dz = _mm256_sub_pd(
            rz, _mm256_load_pd(y2 + rank)
        );
        __m256d d2 = _mm256_mul_pd(dx, dx);
        d2 = _mm256_add_pd(d2, _mm256_mul_pd(dy, dy));
        d2 = _mm256_add_pd(d2, _mm256_mul_pd(dz, dz));
        _mm256_store_pd(distance2 + rank, d2);
    }
    for (; rank < length; ++rank) {
        const double rx = translation[0]
            + rotation[0][0] * x0[rank]
            + rotation[0][1] * x1[rank]
            + rotation[0][2] * x2[rank];
        const double ry = translation[1]
            + rotation[1][0] * x0[rank]
            + rotation[1][1] * x1[rank]
            + rotation[1][2] * x2[rank];
        const double rz = translation[2]
            + rotation[2][0] * x0[rank]
            + rotation[2][1] * x1[rank]
            + rotation[2][2] * x2[rank];
        const double dx = rx - y0[rank];
        const double dy = ry - y1[rank];
        const double dz = rz - y2[rank];
        distance2[rank] = dx * dx + dy * dy + dz * dz;
    }
}

__attribute__((
    target("avx512f,avx512dq,avx512bw,avx512vl,no-fma"),
    optimize("fp-contract=off")
))
static void compute_short_distances_avx512(
    const double* x0,
    const double* x1,
    const double* x2,
    const double* y0,
    const double* y1,
    const double* y2,
    int length,
    const double translation[3],
    const double rotation[3][3],
    double* distance2
) {
    const __m512d vt0 = _mm512_set1_pd(translation[0]);
    const __m512d vt1 = _mm512_set1_pd(translation[1]);
    const __m512d vt2 = _mm512_set1_pd(translation[2]);
    const __m512d vu00 = _mm512_set1_pd(rotation[0][0]);
    const __m512d vu01 = _mm512_set1_pd(rotation[0][1]);
    const __m512d vu02 = _mm512_set1_pd(rotation[0][2]);
    const __m512d vu10 = _mm512_set1_pd(rotation[1][0]);
    const __m512d vu11 = _mm512_set1_pd(rotation[1][1]);
    const __m512d vu12 = _mm512_set1_pd(rotation[1][2]);
    const __m512d vu20 = _mm512_set1_pd(rotation[2][0]);
    const __m512d vu21 = _mm512_set1_pd(rotation[2][1]);
    const __m512d vu22 = _mm512_set1_pd(rotation[2][2]);
    int rank = 0;
    for (; rank + 7 < length; rank += 8) {
        const __m512d vx0 = _mm512_load_pd(x0 + rank);
        const __m512d vx1 = _mm512_load_pd(x1 + rank);
        const __m512d vx2 = _mm512_load_pd(x2 + rank);
        __m512d rx = _mm512_add_pd(vt0, _mm512_mul_pd(vu00, vx0));
        rx = _mm512_add_pd(rx, _mm512_mul_pd(vu01, vx1));
        rx = _mm512_add_pd(rx, _mm512_mul_pd(vu02, vx2));
        __m512d ry = _mm512_add_pd(vt1, _mm512_mul_pd(vu10, vx0));
        ry = _mm512_add_pd(ry, _mm512_mul_pd(vu11, vx1));
        ry = _mm512_add_pd(ry, _mm512_mul_pd(vu12, vx2));
        __m512d rz = _mm512_add_pd(vt2, _mm512_mul_pd(vu20, vx0));
        rz = _mm512_add_pd(rz, _mm512_mul_pd(vu21, vx1));
        rz = _mm512_add_pd(rz, _mm512_mul_pd(vu22, vx2));
        const __m512d dx = _mm512_sub_pd(
            rx, _mm512_load_pd(y0 + rank)
        );
        const __m512d dy = _mm512_sub_pd(
            ry, _mm512_load_pd(y1 + rank)
        );
        const __m512d dz = _mm512_sub_pd(
            rz, _mm512_load_pd(y2 + rank)
        );
        __m512d d2 = _mm512_mul_pd(dx, dx);
        d2 = _mm512_add_pd(d2, _mm512_mul_pd(dy, dy));
        d2 = _mm512_add_pd(d2, _mm512_mul_pd(dz, dz));
        _mm512_store_pd(distance2 + rank, d2);
    }
    if (rank < length) {
        compute_short_distances_default(
            x0 + rank, x1 + rank, x2 + rank,
            y0 + rank, y1 + rank, y2 + rank,
            length - rank, translation, rotation, distance2 + rank
        );
    }
}
#endif

ShortDistanceKernel resolve_short_distance_kernel() {
    if (requested_pose_kernel_isa() == PoseKernelIsa::Scalar) {
        return compute_short_distances_default;
    }
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (requested_pose_kernel_isa() == PoseKernelIsa::Avx512
        && __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl")) {
        return compute_short_distances_avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return compute_short_distances_avx2;
    }
#endif
    return compute_short_distances_default;
}

static void compute_candidate_distances_default(
    const float* x0,
    const float* x1,
    const float* x2,
    const float* y0,
    const float* y1,
    const float* y2,
    int length,
    const Pose& pose,
    double* distance2
) {
    const float r00 = static_cast<float>(pose.rotation[0]);
    const float r01 = static_cast<float>(pose.rotation[3]);
    const float r02 = static_cast<float>(pose.rotation[6]);
    const float r10 = static_cast<float>(pose.rotation[1]);
    const float r11 = static_cast<float>(pose.rotation[4]);
    const float r12 = static_cast<float>(pose.rotation[7]);
    const float r20 = static_cast<float>(pose.rotation[2]);
    const float r21 = static_cast<float>(pose.rotation[5]);
    const float r22 = static_cast<float>(pose.rotation[8]);
    const float t0 = static_cast<float>(pose.translation[0]);
    const float t1 = static_cast<float>(pose.translation[1]);
    const float t2 = static_cast<float>(pose.translation[2]);
    for (int rank = 0; rank < length; ++rank) {
        const float rx = x0[rank] * r00 + x1[rank] * r01
            + x2[rank] * r02 + t0;
        const float ry = x0[rank] * r10 + x1[rank] * r11
            + x2[rank] * r12 + t1;
        const float rz = x0[rank] * r20 + x1[rank] * r21
            + x2[rank] * r22 + t2;
        const float dx = rx - y0[rank];
        const float dy = ry - y1[rank];
        const float dz = rz - y2[rank];
        distance2[rank] = static_cast<double>(
            dx * dx + dy * dy + dz * dz
        );
    }
}

#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,no-fma")))
static void compute_candidate_distances_avx2(
    const float* x0,
    const float* x1,
    const float* x2,
    const float* y0,
    const float* y1,
    const float* y2,
    int length,
    const Pose& pose,
    double* distance2
) {
    const __m256 vr00 = _mm256_set1_ps(static_cast<float>(pose.rotation[0]));
    const __m256 vr01 = _mm256_set1_ps(static_cast<float>(pose.rotation[3]));
    const __m256 vr02 = _mm256_set1_ps(static_cast<float>(pose.rotation[6]));
    const __m256 vr10 = _mm256_set1_ps(static_cast<float>(pose.rotation[1]));
    const __m256 vr11 = _mm256_set1_ps(static_cast<float>(pose.rotation[4]));
    const __m256 vr12 = _mm256_set1_ps(static_cast<float>(pose.rotation[7]));
    const __m256 vr20 = _mm256_set1_ps(static_cast<float>(pose.rotation[2]));
    const __m256 vr21 = _mm256_set1_ps(static_cast<float>(pose.rotation[5]));
    const __m256 vr22 = _mm256_set1_ps(static_cast<float>(pose.rotation[8]));
    const __m256 vt0 = _mm256_set1_ps(static_cast<float>(pose.translation[0]));
    const __m256 vt1 = _mm256_set1_ps(static_cast<float>(pose.translation[1]));
    const __m256 vt2 = _mm256_set1_ps(static_cast<float>(pose.translation[2]));
    int rank = 0;
    for (; rank + 7 < length; rank += 8) {
        const __m256 vx0 = _mm256_load_ps(x0 + rank);
        const __m256 vx1 = _mm256_load_ps(x1 + rank);
        const __m256 vx2 = _mm256_load_ps(x2 + rank);
        __m256 rx = _mm256_mul_ps(vx0, vr00);
        rx = _mm256_add_ps(rx, _mm256_mul_ps(vx1, vr01));
        rx = _mm256_add_ps(rx, _mm256_mul_ps(vx2, vr02));
        rx = _mm256_add_ps(rx, vt0);
        __m256 ry = _mm256_mul_ps(vx0, vr10);
        ry = _mm256_add_ps(ry, _mm256_mul_ps(vx1, vr11));
        ry = _mm256_add_ps(ry, _mm256_mul_ps(vx2, vr12));
        ry = _mm256_add_ps(ry, vt1);
        __m256 rz = _mm256_mul_ps(vx0, vr20);
        rz = _mm256_add_ps(rz, _mm256_mul_ps(vx1, vr21));
        rz = _mm256_add_ps(rz, _mm256_mul_ps(vx2, vr22));
        rz = _mm256_add_ps(rz, vt2);
        const __m256 dx = _mm256_sub_ps(rx, _mm256_load_ps(y0 + rank));
        const __m256 dy = _mm256_sub_ps(ry, _mm256_load_ps(y1 + rank));
        const __m256 dz = _mm256_sub_ps(rz, _mm256_load_ps(y2 + rank));
        __m256 d2 = _mm256_mul_ps(dx, dx);
        d2 = _mm256_add_ps(d2, _mm256_mul_ps(dy, dy));
        d2 = _mm256_add_ps(d2, _mm256_mul_ps(dz, dz));
        _mm256_store_pd(
            distance2 + rank,
            _mm256_cvtps_pd(_mm256_castps256_ps128(d2))
        );
        _mm256_store_pd(
            distance2 + rank + 4,
            _mm256_cvtps_pd(_mm256_extractf128_ps(d2, 1))
        );
    }
    if (rank < length) {
        compute_candidate_distances_default(
            x0 + rank, x1 + rank, x2 + rank,
            y0 + rank, y1 + rank, y2 + rank,
            length - rank, pose, distance2 + rank
        );
    }
}

__attribute__((
    target("avx512f,avx512dq,avx512bw,avx512vl,no-fma"),
    optimize("fp-contract=off")
))
static void compute_candidate_distances_avx512(
    const float* x0,
    const float* x1,
    const float* x2,
    const float* y0,
    const float* y1,
    const float* y2,
    int length,
    const Pose& pose,
    double* distance2
) {
    const __m512 vr00 = _mm512_set1_ps(static_cast<float>(pose.rotation[0]));
    const __m512 vr01 = _mm512_set1_ps(static_cast<float>(pose.rotation[3]));
    const __m512 vr02 = _mm512_set1_ps(static_cast<float>(pose.rotation[6]));
    const __m512 vr10 = _mm512_set1_ps(static_cast<float>(pose.rotation[1]));
    const __m512 vr11 = _mm512_set1_ps(static_cast<float>(pose.rotation[4]));
    const __m512 vr12 = _mm512_set1_ps(static_cast<float>(pose.rotation[7]));
    const __m512 vr20 = _mm512_set1_ps(static_cast<float>(pose.rotation[2]));
    const __m512 vr21 = _mm512_set1_ps(static_cast<float>(pose.rotation[5]));
    const __m512 vr22 = _mm512_set1_ps(static_cast<float>(pose.rotation[8]));
    const __m512 vt0 = _mm512_set1_ps(static_cast<float>(pose.translation[0]));
    const __m512 vt1 = _mm512_set1_ps(static_cast<float>(pose.translation[1]));
    const __m512 vt2 = _mm512_set1_ps(static_cast<float>(pose.translation[2]));
    int rank = 0;
    for (; rank + 15 < length; rank += 16) {
        const __m512 vx0 = _mm512_load_ps(x0 + rank);
        const __m512 vx1 = _mm512_load_ps(x1 + rank);
        const __m512 vx2 = _mm512_load_ps(x2 + rank);
        __m512 rx = _mm512_mul_ps(vx0, vr00);
        rx = _mm512_add_ps(rx, _mm512_mul_ps(vx1, vr01));
        rx = _mm512_add_ps(rx, _mm512_mul_ps(vx2, vr02));
        rx = _mm512_add_ps(rx, vt0);
        __m512 ry = _mm512_mul_ps(vx0, vr10);
        ry = _mm512_add_ps(ry, _mm512_mul_ps(vx1, vr11));
        ry = _mm512_add_ps(ry, _mm512_mul_ps(vx2, vr12));
        ry = _mm512_add_ps(ry, vt1);
        __m512 rz = _mm512_mul_ps(vx0, vr20);
        rz = _mm512_add_ps(rz, _mm512_mul_ps(vx1, vr21));
        rz = _mm512_add_ps(rz, _mm512_mul_ps(vx2, vr22));
        rz = _mm512_add_ps(rz, vt2);
        const __m512 dx = _mm512_sub_ps(rx, _mm512_load_ps(y0 + rank));
        const __m512 dy = _mm512_sub_ps(ry, _mm512_load_ps(y1 + rank));
        const __m512 dz = _mm512_sub_ps(rz, _mm512_load_ps(y2 + rank));
        __m512 d2 = _mm512_mul_ps(dx, dx);
        d2 = _mm512_add_ps(d2, _mm512_mul_ps(dy, dy));
        d2 = _mm512_add_ps(d2, _mm512_mul_ps(dz, dz));
        _mm512_store_pd(
            distance2 + rank,
            _mm512_cvtps_pd(_mm512_castps512_ps256(d2))
        );
        _mm512_store_pd(
            distance2 + rank + 8,
            _mm512_cvtps_pd(_mm512_extractf32x8_ps(d2, 1))
        );
    }
    if (rank < length) {
        compute_candidate_distances_default(
            x0 + rank, x1 + rank, x2 + rank,
            y0 + rank, y1 + rank, y2 + rank,
            length - rank, pose, distance2 + rank
        );
    }
}
#endif

CandidateDistanceKernel resolve_candidate_distance_kernel() {
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    if (requested_pose_kernel_isa() == PoseKernelIsa::Scalar) {
        return compute_candidate_distances_default;
    }
    __builtin_cpu_init();
    if (requested_pose_kernel_isa() == PoseKernelIsa::Avx512
        && __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl")) {
        return compute_candidate_distances_avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return compute_candidate_distances_avx2;
    }
#endif
    return compute_candidate_distances_default;
}

static std::uint32_t compute_support_mask_default(
    const double* distance2,
    int length,
    double cutoff2
) {
    std::uint32_t support = 0U;
    for (int rank = 0; rank < length; ++rank) {
        if (distance2[rank] < cutoff2) {
            support |= std::uint32_t{1} << rank;
        }
    }
    return support;
}

#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,no-fma")))
static std::uint32_t compute_support_mask_avx2(
    const double* distance2,
    int length,
    double cutoff2
) {
    const __m256d cutoff = _mm256_set1_pd(cutoff2);
    std::uint32_t support = 0U;
    int rank = 0;
    for (; rank + 3 < length; rank += 4) {
        const __m256d values = _mm256_load_pd(distance2 + rank);
        const int bits = _mm256_movemask_pd(
            _mm256_cmp_pd(values, cutoff, _CMP_LT_OQ)
        );
        support |= static_cast<std::uint32_t>(bits) << rank;
    }
    for (; rank < length; ++rank) {
        if (distance2[rank] < cutoff2) {
            support |= std::uint32_t{1} << rank;
        }
    }
    return support;
}

__attribute__((
    target("avx512f,avx512dq,avx512bw,avx512vl,no-fma"),
    optimize("fp-contract=off")
))
static std::uint32_t compute_support_mask_avx512(
    const double* distance2,
    int length,
    double cutoff2
) {
    const __m512d cutoff = _mm512_set1_pd(cutoff2);
    std::uint32_t support = 0U;
    int rank = 0;
    for (; rank + 7 < length; rank += 8) {
        const __m512d values = _mm512_load_pd(distance2 + rank);
        const __mmask8 bits = _mm512_cmp_pd_mask(
            values, cutoff, _CMP_LT_OQ
        );
        support |= static_cast<std::uint32_t>(bits) << rank;
    }
    for (; rank < length; ++rank) {
        if (distance2[rank] < cutoff2) {
            support |= std::uint32_t{1} << rank;
        }
    }
    return support;
}
#endif

SupportMaskKernel resolve_support_mask_kernel() {
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    if (requested_pose_kernel_isa() == PoseKernelIsa::Scalar) {
        return compute_support_mask_default;
    }
    __builtin_cpu_init();
    if (requested_pose_kernel_isa() == PoseKernelIsa::Avx512
        && __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl")) {
        return compute_support_mask_avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return compute_support_mask_avx2;
    }
#endif
    return compute_support_mask_default;
}

static double compute_score_support_default(
    const double* distance2,
    int length,
    double inverse_d02,
    double cutoff2,
    std::uint32_t& support
) {
    support = 0U;
    double score_sum = 0.0;
    for (int rank = 0; rank < length; ++rank) {
        const double value = distance2[rank];
        score_sum += 1.0 / (1.0 + value * inverse_d02);
        if (value < cutoff2) support |= std::uint32_t{1} << rank;
    }
    return score_sum;
}

#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,no-fma")))
static double compute_score_support_avx2(
    const double* distance2,
    int length,
    double inverse_d02,
    double cutoff2,
    std::uint32_t& support
) {
    alignas(32) double terms[32];
    const __m256d inverse = _mm256_set1_pd(inverse_d02);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d cutoff = _mm256_set1_pd(cutoff2);
    support = 0U;
    int rank = 0;
    for (; rank + 3 < length; rank += 4) {
        const __m256d values = _mm256_load_pd(distance2 + rank);
        const __m256d denominator = _mm256_add_pd(
            one, _mm256_mul_pd(values, inverse)
        );
        _mm256_store_pd(
            terms + rank, _mm256_div_pd(one, denominator)
        );
        const int bits = _mm256_movemask_pd(
            _mm256_cmp_pd(values, cutoff, _CMP_LT_OQ)
        );
        support |= static_cast<std::uint32_t>(bits) << rank;
    }
    for (; rank < length; ++rank) {
        const double value = distance2[rank];
        terms[rank] = 1.0 / (1.0 + value * inverse_d02);
        if (value < cutoff2) support |= std::uint32_t{1} << rank;
    }
    double score_sum = 0.0;
    for (rank = 0; rank < length; ++rank) score_sum += terms[rank];
    return score_sum;
}

__attribute__((
    target("avx512f,avx512dq,avx512bw,avx512vl,no-fma"),
    optimize("fp-contract=off")
))
static double compute_score_support_avx512(
    const double* distance2,
    int length,
    double inverse_d02,
    double cutoff2,
    std::uint32_t& support
) {
    alignas(64) double terms[32];
    const __m512d inverse = _mm512_set1_pd(inverse_d02);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d cutoff = _mm512_set1_pd(cutoff2);
    support = 0U;
    int rank = 0;
    for (; rank + 7 < length; rank += 8) {
        const __m512d values = _mm512_load_pd(distance2 + rank);
        const __m512d denominator = _mm512_add_pd(
            one, _mm512_mul_pd(values, inverse)
        );
        _mm512_store_pd(terms + rank, _mm512_div_pd(one, denominator));
        const __mmask8 bits = _mm512_cmp_pd_mask(
            values, cutoff, _CMP_LT_OQ
        );
        support |= static_cast<std::uint32_t>(bits) << rank;
    }
    for (; rank < length; ++rank) {
        const double value = distance2[rank];
        terms[rank] = 1.0 / (1.0 + value * inverse_d02);
        if (value < cutoff2) support |= std::uint32_t{1} << rank;
    }
    double score_sum = 0.0;
    for (rank = 0; rank < length; ++rank) score_sum += terms[rank];
    return score_sum;
}
#endif

ScoreSupportKernel resolve_score_support_kernel() {
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    if (requested_pose_kernel_isa() == PoseKernelIsa::Scalar) {
        return compute_score_support_default;
    }
    __builtin_cpu_init();
    if (requested_pose_kernel_isa() == PoseKernelIsa::Avx512
        && __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl")) {
        return compute_score_support_avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return compute_score_support_avx2;
    }
#endif
    return compute_score_support_default;
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
