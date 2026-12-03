#include "internal.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

namespace {

std::uint32_t full_mask(int length) {
    return length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << length) - 1U;
}

}  // namespace

std::uint64_t correspondence_code(
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int query_length,
    int target_length
) {
    return static_cast<std::uint64_t>(full_mask(query_length) ^ query_mask)
        | (static_cast<std::uint64_t>(
            full_mask(target_length) ^ target_mask
        ) << 32);
}

bool correspondence_lex_less(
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

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
