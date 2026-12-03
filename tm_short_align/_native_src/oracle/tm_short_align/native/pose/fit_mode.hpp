#pragma once

#include <cstdint>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

enum class DiagnosticFitMode : std::uint8_t {
    FragmentTwoPoint = 0,
    FragmentKabschPrefix = 1,
    InternalSupportKabsch = 2,
    OuterSupportKabsch = 3,
};

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
