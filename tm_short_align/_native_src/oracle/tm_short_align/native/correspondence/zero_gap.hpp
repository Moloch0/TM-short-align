#pragma once

#include "../types.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace correspondence_detail {

void run_zero_gap_batched_dp(
    int pose_count,
    const DPTopologyPlan& plan,
    BatchedDPWorkspace& workspace,
    DPResult* results
);

}  // namespace correspondence_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
