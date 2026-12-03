#pragma once

#include "../types.hpp"

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace correspondence_detail {

const DPTopologyPlan& prepare_topology_plan(
    BatchedDPWorkspace& workspace,
    int query_length,
    int target_length,
    int min_matches,
    int max_matches
);

}  // namespace correspondence_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
