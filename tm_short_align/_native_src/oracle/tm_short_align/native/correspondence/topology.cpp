#include "topology.hpp"

#include <algorithm>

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
) {
    DPTopologyPlan& plan = workspace.topology_plan;
    if (workspace.topology_plan_valid
        && plan.query_length == query_length
        && plan.target_length == target_length
        && plan.min_matches == min_matches
        && plan.max_matches == max_matches) {
        return plan;
    }

    plan = DPTopologyPlan{};
    plan.query_length = query_length;
    plan.target_length = target_length;
    plan.min_matches = min_matches;
    plan.max_matches = max_matches;
    const int query_deletions = query_length - min_matches;
    const int target_deletions = target_length - min_matches;
    plan.deletion_columns = target_deletions + 1;
    plan.compact_plane = static_cast<std::size_t>(query_deletions + 1)
        * plan.deletion_columns;

    std::size_t weight_positions = 0;
    for (int query_index = 0;
         query_index < query_length;
         ++query_index) {
        const int first_target = std::max(
            0, query_index - query_deletions
        );
        const int target_end = std::min(
            target_length,
            query_index + target_deletions + 1
        );
        plan.weight_row_offsets[query_index] = weight_positions;
        plan.weight_first_target[query_index] = first_target;
        plan.weight_target_end[query_index] = target_end;
        weight_positions += static_cast<std::size_t>(
            target_end - first_target
        );
    }
    plan.weight_row_offsets[query_length] = weight_positions;
    plan.weight_positions = weight_positions;

    plan.operations.clear();
    plan.layers.clear();
    plan.operations.reserve(
        static_cast<std::size_t>(max_matches) * plan.compact_plane
    );
    plan.layers.reserve(max_matches);
    for (int matched_length = 1;
         matched_length <= max_matches;
         ++matched_length) {
        DPTopologyLayer layer;
        layer.matched_length = static_cast<std::uint8_t>(matched_length);
        layer.operation_begin = static_cast<std::uint16_t>(
            plan.operations.size()
        );
        const int maximum_query_deletions = query_length
            - std::max(min_matches, matched_length);
        const int maximum_target_deletions = target_length
            - std::max(min_matches, matched_length);
        for (int deleted_query = 0;
             deleted_query <= maximum_query_deletions;
             ++deleted_query) {
            for (int deleted_target = 0;
                 deleted_target <= maximum_target_deletions;
                 ++deleted_target) {
                const int query_index = matched_length
                    + deleted_query - 1;
                const int target_index = matched_length
                    + deleted_target - 1;
                DPTopologyStateOp operation;
                operation.state = static_cast<std::uint16_t>(
                    deleted_query * plan.deletion_columns + deleted_target
                );
                operation.previous_state = operation.state;
                operation.weight_position = static_cast<std::uint16_t>(
                    plan.weight_row_offsets[query_index]
                    + static_cast<std::size_t>(
                        target_index
                        - plan.weight_first_target[query_index]
                    )
                );
                operation.match_lex_bit =
                    (std::uint64_t{1} << (63 - query_index))
                    | (std::uint64_t{1} << (31 - target_index));
                if (deleted_query > 0) {
                    operation.sources |= 1U;
                    operation.up_state = static_cast<std::uint16_t>(
                        operation.state - plan.deletion_columns
                    );
                }
                if (deleted_target > 0) {
                    operation.sources |= 2U;
                    operation.left_state = static_cast<std::uint16_t>(
                        operation.state - 1
                    );
                }
                plan.operations.push_back(operation);
            }
        }
        layer.operation_end = static_cast<std::uint16_t>(
            plan.operations.size()
        );
        if (matched_length >= min_matches) {
            layer.has_terminal = true;
            layer.terminal_state = static_cast<std::uint16_t>(
                (query_length - matched_length) * plan.deletion_columns
                + target_length - matched_length
            );
        }
        plan.layers.push_back(layer);
    }
    workspace.topology_plan_valid = true;
    return plan;
}

}  // namespace correspondence_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
