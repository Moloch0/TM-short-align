#pragma once

#include "../types.hpp"
#include <cstdint>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

using ShortDistanceKernel = void (*)(
    const double*, const double*, const double*,
    const double*, const double*, const double*,
    int, const double[3], const double[3][3], double*
);

using CandidateDistanceKernel = void (*)(
    const float*, const float*, const float*,
    const float*, const float*, const float*,
    int, const Pose&, double*
);

using SupportMaskKernel = std::uint32_t (*)(
    const double*, int, double
);
using ScoreSupportKernel = double (*)(
    const double*, int, double, double, std::uint32_t&
);

ShortDistanceKernel resolve_short_distance_kernel();
CandidateDistanceKernel resolve_candidate_distance_kernel();
SupportMaskKernel resolve_support_mask_kernel();
ScoreSupportKernel resolve_score_support_kernel();

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
