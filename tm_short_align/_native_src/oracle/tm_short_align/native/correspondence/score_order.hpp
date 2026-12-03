#pragma once

#include <cstdint>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace correspondence_detail {

constexpr double kScoreTolerance = 1.0e-12;

inline bool masks_lex_less(
    std::uint32_t first_query_mask,
    std::uint32_t first_target_mask,
    std::uint32_t second_query_mask,
    std::uint32_t second_target_mask
) {
    const std::uint32_t query_difference =
        first_query_mask ^ second_query_mask;
    if (query_difference != 0U) {
        const std::uint32_t first_difference = query_difference
            & (0U - query_difference);
        return (first_query_mask & first_difference) != 0U;
    }
    const std::uint32_t target_difference =
        first_target_mask ^ second_target_mask;
    if (target_difference == 0U) {
        return false;
    }
    const std::uint32_t first_difference = target_difference
        & (0U - target_difference);
    return (first_target_mask & first_difference) != 0U;
}

inline bool same_length_better(
    double first_score,
    std::uint32_t first_query_mask,
    std::uint32_t first_target_mask,
    double second_score,
    std::uint32_t second_query_mask,
    std::uint32_t second_target_mask
) {
    if (first_score > second_score + kScoreTolerance) {
        return true;
    }
    if (second_score > first_score + kScoreTolerance) {
        return false;
    }
    return masks_lex_less(
        first_query_mask,
        first_target_mask,
        second_query_mask,
        second_target_mask
    );
}

}  // namespace correspondence_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
