#include "zero_gap.hpp"
#include "score_order.hpp"
#include "../internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace correspondence_detail {

namespace {

std::uint32_t reverse_bits(std::uint32_t value) {
    value = ((value >> 1) & 0x55555555U)
        | ((value & 0x55555555U) << 1);
    value = ((value >> 2) & 0x33333333U)
        | ((value & 0x33333333U) << 2);
    value = ((value >> 4) & 0x0f0f0f0fU)
        | ((value & 0x0f0f0f0fU) << 4);
    value = ((value >> 8) & 0x00ff00ffU)
        | ((value & 0x00ff00ffU) << 8);
    return (value >> 16) | (value << 16);
}

void lex_key_to_masks(
    std::uint64_t key,
    std::uint32_t& query_mask,
    std::uint32_t& target_mask
) {
    query_mask = reverse_bits(static_cast<std::uint32_t>(key >> 32));
    target_mask = reverse_bits(static_cast<std::uint32_t>(key));
}

bool same_length_better(
    double first_score,
    std::uint64_t first_lex_key,
    double second_score,
    std::uint64_t second_lex_key
) {
    if (first_score > second_score + kScoreTolerance) {
        return true;
    }
    if (second_score > first_score + kScoreTolerance) {
        return false;
    }
    return first_lex_key > second_lex_key;
}

template <bool HasUp, bool HasLeft>
inline void update_zero_gap_state_default(
    const double* previous_score,
    const std::uint64_t* previous_key,
    const double* weights,
    const double* up_score,
    const std::uint64_t* up_key,
    const double* left_score,
    const std::uint64_t* left_key,
    std::uint64_t match_lex_bit,
    int lanes,
    double* output_score,
    std::uint64_t* output_key
) {
    for (int lane = 0; lane < lanes; ++lane) {
        double best_score = previous_score[lane] + weights[lane];
        std::uint64_t best_key = previous_key[lane] | match_lex_bit;
        if (HasUp && same_length_better(
                up_score[lane], up_key[lane], best_score, best_key
            )) {
            best_score = up_score[lane];
            best_key = up_key[lane];
        }
        if (HasLeft && same_length_better(
                left_score[lane], left_key[lane], best_score, best_key
            )) {
            best_score = left_score[lane];
            best_key = left_key[lane];
        }
        output_score[lane] = best_score;
        output_key[lane] = best_key;
    }
}

#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,no-fma"), always_inline))
inline void consider_zero_gap_source_avx2(
    const double* candidate_scores,
    const std::uint64_t* candidate_keys,
    int lane,
    __m256d tolerance,
    __m256i sign_bit,
    __m256i all_bits,
    __m256d& best_score,
    __m256i& best_key
) {
    const __m256d candidate_score = _mm256_loadu_pd(
        candidate_scores + lane
    );
    const __m256i candidate_key = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(candidate_keys + lane)
    );
    const __m256d candidate_better = _mm256_cmp_pd(
        candidate_score,
        _mm256_add_pd(best_score, tolerance),
        _CMP_GT_OQ
    );
    const __m256d best_better = _mm256_cmp_pd(
        best_score,
        _mm256_add_pd(candidate_score, tolerance),
        _CMP_GT_OQ
    );
    const __m256i tied = _mm256_andnot_si256(
        _mm256_or_si256(
            _mm256_castpd_si256(candidate_better),
            _mm256_castpd_si256(best_better)
        ),
        all_bits
    );
    const __m256i key_better = _mm256_cmpgt_epi64(
        _mm256_xor_si256(candidate_key, sign_bit),
        _mm256_xor_si256(best_key, sign_bit)
    );
    const __m256i choose = _mm256_or_si256(
        _mm256_castpd_si256(candidate_better),
        _mm256_and_si256(tied, key_better)
    );
    best_score = _mm256_blendv_pd(
        best_score,
        candidate_score,
        _mm256_castsi256_pd(choose)
    );
    best_key = _mm256_blendv_epi8(
        best_key, candidate_key, choose
    );
}

template <bool HasUp, bool HasLeft>
__attribute__((target("avx2,no-fma")))
void update_zero_gap_state_avx2(
    const double* previous_score,
    const std::uint64_t* previous_key,
    const double* weights,
    const double* up_score,
    const std::uint64_t* up_key,
    const double* left_score,
    const std::uint64_t* left_key,
    std::uint64_t match_lex_bit,
    int lanes,
    double* output_score,
    std::uint64_t* output_key
) {
    const __m256d tolerance = _mm256_set1_pd(kScoreTolerance);
    const __m256i match_bit = _mm256_set1_epi64x(
        static_cast<long long>(match_lex_bit)
    );
    const __m256i sign_bit = _mm256_set1_epi64x(
        std::numeric_limits<long long>::min()
    );
    const __m256i all_bits = _mm256_set1_epi64x(-1);
    int lane = 0;
    for (; lane + 3 < lanes; lane += 4) {
        __m256d best_score = _mm256_add_pd(
            _mm256_loadu_pd(previous_score + lane),
            _mm256_loadu_pd(weights + lane)
        );
        __m256i best_key = _mm256_or_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                previous_key + lane
            )),
            match_bit
        );
        if (HasUp) {
            consider_zero_gap_source_avx2(
                up_score, up_key, lane, tolerance, sign_bit, all_bits,
                best_score, best_key
            );
        }
        if (HasLeft) {
            consider_zero_gap_source_avx2(
                left_score, left_key, lane, tolerance, sign_bit, all_bits,
                best_score, best_key
            );
        }
        _mm256_storeu_pd(output_score + lane, best_score);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(output_key + lane), best_key
        );
    }
    update_zero_gap_state_default<HasUp, HasLeft>(
        previous_score + lane,
        previous_key + lane,
        weights + lane,
        HasUp ? up_score + lane : nullptr,
        HasUp ? up_key + lane : nullptr,
        HasLeft ? left_score + lane : nullptr,
        HasLeft ? left_key + lane : nullptr,
        match_lex_bit,
        lanes - lane,
        output_score + lane,
        output_key + lane
    );
}

template <bool HasUp, bool HasLeft>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,no-fma")))
void update_zero_gap_state_avx512(
    const double* previous_score,
    const std::uint64_t* previous_key,
    const double* weights,
    const double* up_score,
    const std::uint64_t* up_key,
    const double* left_score,
    const std::uint64_t* left_key,
    std::uint64_t match_lex_bit,
    int lanes,
    double* output_score,
    std::uint64_t* output_key
) {
    const __m512d tolerance = _mm512_set1_pd(kScoreTolerance);
    const __m512i match_bit = _mm512_set1_epi64(
        static_cast<long long>(match_lex_bit)
    );
    int lane = 0;
    for (; lane + 7 < lanes; lane += 8) {
        __m512d best_score = _mm512_add_pd(
            _mm512_loadu_pd(previous_score + lane),
            _mm512_loadu_pd(weights + lane)
        );
        __m512i best_key = _mm512_or_si512(
            _mm512_loadu_si512(
                reinterpret_cast<const void*>(previous_key + lane)
            ),
            match_bit
        );
        if (HasUp) {
            const __m512d candidate_score = _mm512_loadu_pd(
                up_score + lane
            );
            const __m512i candidate_key = _mm512_loadu_si512(
                reinterpret_cast<const void*>(up_key + lane)
            );
            const __mmask8 candidate_better = _mm512_cmp_pd_mask(
                candidate_score,
                _mm512_add_pd(best_score, tolerance),
                _CMP_GT_OQ
            );
            const __mmask8 best_better = _mm512_cmp_pd_mask(
                best_score,
                _mm512_add_pd(candidate_score, tolerance),
                _CMP_GT_OQ
            );
            const __mmask8 tied = static_cast<__mmask8>(
                ~(candidate_better | best_better)
            );
            const __mmask8 key_better = _mm512_cmp_epu64_mask(
                candidate_key, best_key, _MM_CMPINT_GT
            );
            const __mmask8 choose = candidate_better | (tied & key_better);
            best_score = _mm512_mask_blend_pd(
                choose, best_score, candidate_score
            );
            best_key = _mm512_mask_blend_epi64(
                choose, best_key, candidate_key
            );
        }
        if (HasLeft) {
            const __m512d candidate_score = _mm512_loadu_pd(
                left_score + lane
            );
            const __m512i candidate_key = _mm512_loadu_si512(
                reinterpret_cast<const void*>(left_key + lane)
            );
            const __mmask8 candidate_better = _mm512_cmp_pd_mask(
                candidate_score,
                _mm512_add_pd(best_score, tolerance),
                _CMP_GT_OQ
            );
            const __mmask8 best_better = _mm512_cmp_pd_mask(
                best_score,
                _mm512_add_pd(candidate_score, tolerance),
                _CMP_GT_OQ
            );
            const __mmask8 tied = static_cast<__mmask8>(
                ~(candidate_better | best_better)
            );
            const __mmask8 key_better = _mm512_cmp_epu64_mask(
                candidate_key, best_key, _MM_CMPINT_GT
            );
            const __mmask8 choose = candidate_better | (tied & key_better);
            best_score = _mm512_mask_blend_pd(
                choose, best_score, candidate_score
            );
            best_key = _mm512_mask_blend_epi64(
                choose, best_key, candidate_key
            );
        }
        _mm512_storeu_pd(output_score + lane, best_score);
        _mm512_storeu_si512(
            reinterpret_cast<void*>(output_key + lane), best_key
        );
    }
    update_zero_gap_state_default<HasUp, HasLeft>(
        previous_score + lane,
        previous_key + lane,
        weights + lane,
        HasUp ? up_score + lane : nullptr,
        HasUp ? up_key + lane : nullptr,
        HasLeft ? left_score + lane : nullptr,
        HasLeft ? left_key + lane : nullptr,
        match_lex_bit,
        lanes - lane,
        output_score + lane,
        output_key + lane
    );
}
#endif

enum class ZeroGapKernelKind : std::uint8_t {
    Scalar,
    Avx2,
    Avx512,
};

ZeroGapKernelKind resolve_zero_gap_kernel_kind() {
    const char* requested = std::getenv("PEPCLUST_TM_SHORT_DP_ISA");
    if (requested != nullptr && std::strcmp(requested, "scalar") == 0) {
        return ZeroGapKernelKind::Scalar;
    }
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    const bool have_avx512 = __builtin_cpu_supports("avx512f")
        && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl");
    const bool have_avx2 = __builtin_cpu_supports("avx2");
    if (requested != nullptr && std::strcmp(requested, "avx2") == 0) {
        return have_avx2
            ? ZeroGapKernelKind::Avx2
            : ZeroGapKernelKind::Scalar;
    }
    if (requested != nullptr && std::strcmp(requested, "avx512") == 0) {
        if (!have_avx512) {
            return have_avx2
                ? ZeroGapKernelKind::Avx2
                : ZeroGapKernelKind::Scalar;
        }
        return ZeroGapKernelKind::Avx512;
    }
    if (have_avx512) {
        return ZeroGapKernelKind::Avx512;
    }
    if (have_avx2) {
        return ZeroGapKernelKind::Avx2;
    }
#endif
    return ZeroGapKernelKind::Scalar;
}

template <ZeroGapKernelKind Kind, bool HasUp, bool HasLeft>
inline void run_zero_gap_operation(
    const DPTopologyStateOp& operation,
    std::size_t lanes,
    int pose_count,
    BatchedDPWorkspace& workspace
) {
    const std::size_t state =
        static_cast<std::size_t>(operation.state) * lanes;
    const std::size_t previous =
        static_cast<std::size_t>(operation.previous_state) * lanes;
    const double* up_score = HasUp
        ? workspace.current_match_score.data()
            + static_cast<std::size_t>(operation.up_state) * lanes
        : nullptr;
    const std::uint64_t* up_key = HasUp
        ? workspace.current_match_lex_key.data()
            + static_cast<std::size_t>(operation.up_state) * lanes
        : nullptr;
    const double* left_score = HasLeft
        ? workspace.current_match_score.data()
            + static_cast<std::size_t>(operation.left_state) * lanes
        : nullptr;
    const std::uint64_t* left_key = HasLeft
        ? workspace.current_match_lex_key.data()
            + static_cast<std::size_t>(operation.left_state) * lanes
        : nullptr;
    const double* previous_score =
        workspace.previous_match_score.data() + previous;
    const std::uint64_t* previous_key =
        workspace.previous_match_lex_key.data() + previous;
    const double* weights = workspace.weights.data()
        + static_cast<std::size_t>(operation.weight_position) * lanes;
    double* output_score = workspace.current_match_score.data() + state;
    std::uint64_t* output_key =
        workspace.current_match_lex_key.data() + state;
#if (defined(__GNUC__) || defined(__clang__)) \
    && (defined(__x86_64__) || defined(__i386__))
    if (Kind == ZeroGapKernelKind::Avx512) {
        update_zero_gap_state_avx512<HasUp, HasLeft>(
            previous_score,
            previous_key,
            weights,
            up_score,
            up_key,
            left_score,
            left_key,
            operation.match_lex_bit,
            pose_count,
            output_score,
            output_key
        );
        return;
    }
    if (Kind == ZeroGapKernelKind::Avx2) {
        update_zero_gap_state_avx2<HasUp, HasLeft>(
            previous_score,
            previous_key,
            weights,
            up_score,
            up_key,
            left_score,
            left_key,
            operation.match_lex_bit,
            pose_count,
            output_score,
            output_key
        );
        return;
    }
#endif
    update_zero_gap_state_default<HasUp, HasLeft>(
        previous_score,
        previous_key,
        weights,
        up_score,
        up_key,
        left_score,
        left_key,
        operation.match_lex_bit,
        pose_count,
        output_score,
        output_key
    );
}

template <ZeroGapKernelKind Kind>
void run_zero_gap_batched_dp_impl(
    int pose_count,
    const DPTopologyPlan& plan,
    BatchedDPWorkspace& workspace,
    DPResult* results
) {
    const std::size_t lanes = static_cast<std::size_t>(pose_count);
    const std::size_t plane_values = plan.compact_plane * lanes;
    const double negative_infinity =
        -std::numeric_limits<double>::infinity();
    // F_0(i,j)=0: before the first match, any legal prefix deletions have
    // zero score.  For gap_open==0 the match/gap distinction disappears and
    // one score/mask state is sufficient for every (k, deleted_q, deleted_t).
    workspace.previous_match_score.assign(plane_values, 0.0);
    workspace.current_match_score.resize(plane_values);
    workspace.previous_match_lex_key.assign(plane_values, 0U);
    workspace.current_match_lex_key.resize(plane_values);
    workspace.best_score.assign(pose_count, negative_infinity);
    workspace.best_lex_key.assign(pose_count, 0U);
    workspace.best_matched_length.assign(pose_count, -1);

    for (const DPTopologyLayer& layer : plan.layers) {
        for (std::size_t operation_index = layer.operation_begin;
             operation_index < layer.operation_end;
             ++operation_index) {
            const DPTopologyStateOp& operation =
                plan.operations[operation_index];
            switch (operation.sources) {
                case 0U:
                    run_zero_gap_operation<Kind, false, false>(
                        operation, lanes, pose_count, workspace
                    );
                    break;
                case 1U:
                    run_zero_gap_operation<Kind, true, false>(
                        operation, lanes, pose_count, workspace
                    );
                    break;
                case 2U:
                    run_zero_gap_operation<Kind, false, true>(
                        operation, lanes, pose_count, workspace
                    );
                    break;
                default:
                    run_zero_gap_operation<Kind, true, true>(
                        operation, lanes, pose_count, workspace
                    );
                    break;
            }
        }

        if (layer.has_terminal) {
            const std::size_t terminal =
                static_cast<std::size_t>(layer.terminal_state) * lanes;
            for (int pose_index = 0;
                 pose_index < pose_count;
                 ++pose_index) {
                const std::size_t lane = terminal
                    + static_cast<std::size_t>(pose_index);
                const double candidate_score =
                    workspace.current_match_score[lane];
                const std::uint64_t candidate_lex_key =
                    workspace.current_match_lex_key[lane];
                const int previous_length =
                    workspace.best_matched_length[pose_index];
                const bool better_score = candidate_score
                    > workspace.best_score[pose_index] + kScoreTolerance;
                const bool tied_score = !better_score
                    && !(workspace.best_score[pose_index]
                        > candidate_score + kScoreTolerance);
                if (
                    previous_length < 0
                    || better_score
                    || (
                        tied_score
                        && (
                            layer.matched_length > previous_length
                            || (
                                layer.matched_length == previous_length
                                && candidate_lex_key
                                    > workspace.best_lex_key[pose_index]
                            )
                        )
                    )
                ) {
                    workspace.best_score[pose_index] = candidate_score;
                    workspace.best_lex_key[pose_index] = candidate_lex_key;
                    workspace.best_matched_length[pose_index] =
                        layer.matched_length;
                }
            }
        }

        workspace.previous_match_score.swap(
            workspace.current_match_score
        );
        workspace.previous_match_lex_key.swap(
            workspace.current_match_lex_key
        );
    }

    for (int pose_index = 0; pose_index < pose_count; ++pose_index) {
        if (workspace.best_matched_length[pose_index] < 0) {
            throw std::runtime_error(
                "zero-gap TM correspondence DP produced no legal alignment"
            );
        }
        DPResult& result = results[pose_index];
        result.score_sum = workspace.best_score[pose_index];
        lex_key_to_masks(
            workspace.best_lex_key[pose_index],
            result.query_mask,
            result.target_mask
        );
        result.matched_length = workspace.best_matched_length[pose_index];
        result.code = correspondence_code(
            result.query_mask,
            result.target_mask,
            plan.query_length,
            plan.target_length
        );
    }
}

}  // namespace

void run_zero_gap_batched_dp(
    int pose_count,
    const DPTopologyPlan& plan,
    BatchedDPWorkspace& workspace,
    DPResult* results
) {
    static const ZeroGapKernelKind kernel_kind =
        resolve_zero_gap_kernel_kind();
    if (kernel_kind == ZeroGapKernelKind::Avx512) {
        run_zero_gap_batched_dp_impl<ZeroGapKernelKind::Avx512>(
            pose_count, plan, workspace, results
        );
    } else if (kernel_kind == ZeroGapKernelKind::Avx2) {
        run_zero_gap_batched_dp_impl<ZeroGapKernelKind::Avx2>(
            pose_count, plan, workspace, results
        );
    } else {
        run_zero_gap_batched_dp_impl<ZeroGapKernelKind::Scalar>(
            pose_count, plan, workspace, results
        );
    }
}

}  // namespace correspondence_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
