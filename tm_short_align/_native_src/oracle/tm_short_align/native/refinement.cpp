#include "internal.hpp"
#include "../../tm_score/score_mode.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace {

constexpr double kFinalScoreTolerance = 1.0e-12;

PairPoseKey pose_key(const Pose& pose) {
    PairPoseKey key;
    static_assert(
        sizeof(ResultScalar) == sizeof(std::uint64_t), "double pose key"
    );
    for (int index = 0; index < 9; ++index) {
        const ResultScalar value = pose.rotation[index] == ResultScalar{0}
            ? ResultScalar{0}
            : pose.rotation[index];
        std::memcpy(&key.words[index], &value, sizeof(std::uint64_t));
    }
    for (int index = 0; index < 3; ++index) {
        const ResultScalar value = pose.translation[index] == ResultScalar{0}
            ? ResultScalar{0}
            : pose.translation[index];
        std::memcpy(&key.words[9 + index], &value, sizeof(std::uint64_t));
    }
    return key;
}

bool pose_lex_less(const Pose& first, const Pose& second) {
    return pose_key(first).words < pose_key(second).words;
}

bool is_contiguous_window_mask(
    std::uint32_t mask,
    int chain_length,
    int matched_length
) {
    if (
        mask == 0U
        || chain_length <= 0
        || chain_length > 32
        || matched_length <= 0
        || matched_length > chain_length
    ) {
        return false;
    }
    const std::uint32_t valid_mask = chain_length == 32
        ? std::numeric_limits<std::uint32_t>::max()
        : (std::uint32_t{1} << chain_length) - 1U;
    if ((mask & ~valid_mask) != 0U) {
        return false;
    }
    while ((mask & 1U) == 0U) {
        mask >>= 1U;
    }
    int run_length = 0;
    while ((mask & 1U) != 0U) {
        ++run_length;
        mask >>= 1U;
    }
    return mask == 0U && run_length == matched_length;
}

bool pose_result_better(
    const PoseRefinementResult& first,
    const PoseRefinementResult& second
) {
    if (first.score > second.score + kFinalScoreTolerance) return true;
    if (second.score > first.score + kFinalScoreTolerance) return false;
    return pose_lex_less(first.pose, second.pose);
}

bool final_better(
    double first_score,
    const AlignmentState& first_state,
    double second_score,
    const AlignmentState& second_state
) {
    if (first_score > second_score + kFinalScoreTolerance) return true;
    if (second_score > first_score + kFinalScoreTolerance) return false;
    if (first_state.matched_length != second_state.matched_length) {
        return first_state.matched_length > second_state.matched_length;
    }
    if (first_state.code != second_state.code) {
        return correspondence_lex_less(
            first_state.query_mask,
            first_state.target_mask,
            second_state.query_mask,
            second_state.target_mask
        );
    }
    return pose_lex_less(first_state.pose, second_state.pose);
}

void run_batched_dp(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    double alignment_d0,
    double gap_open,
    AlignmentMode alignment_mode,
    int min_matches,
    int max_matches,
    PairWorkspace& workspace
) {
    constexpr std::size_t kLaneBlock = 192;
    workspace.dp_results.resize(workspace.dp_poses.size());
    for (std::size_t begin = 0;
         begin < workspace.dp_poses.size();
         begin += kLaneBlock) {
        const int count = static_cast<int>(std::min<std::size_t>(
            kLaneBlock,
            workspace.dp_poses.size() - begin
        ));
        if (alignment_mode == AlignmentMode::Gapless) {
            fixed_pose_tm_gapless_batch(
                query,
                target,
                query_length,
                target_length,
                workspace.dp_poses.data() + begin,
                count,
                alignment_d0,
                min_matches,
                max_matches,
                workspace.batched_dp,
                workspace.dp_results.data() + begin
            );
        } else {
            fixed_pose_tm_dp_batch(
                query,
                target,
                query_length,
                target_length,
                workspace.dp_poses.data() + begin,
                count,
                alignment_d0,
                gap_open,
                min_matches,
                max_matches,
                workspace.batched_dp,
                workspace.dp_results.data() + begin
            );
        }
    }
}

}  // namespace

AlignmentOutput align_from_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    double alignment_d0,
    double gap_open,
    AlignmentMode alignment_mode,
    int min_matches,
    int max_matches,
    MinimumWindowPolicy minimum_window,
    ScaleOrder scale_order,
    CorrespondencePoseSolver correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    PairWorkspace& workspace
) {
    const bool reuse_gapless_buffers =
        alignment_mode == AlignmentMode::Gapless
        && correspondence_pose_solver == CorrespondencePoseSolver::FullRefine;
    if (
        workspace.seeds.empty()
        || refinement_iterations < 0
        || (
            alignment_mode == AlignmentMode::Gapless
            && gap_open != 0.0
        )
    ) {
        throw std::invalid_argument("invalid TM-short alignment inputs");
    }
    workspace.dp_poses.clear();
    workspace.dp_results.clear();
    // A full-diagonal correspondence has no matched pairs in common with
    // another diagonal. Capped windows and explicit seed correspondences can
    // overlap, so keep their cross-correspondence fits.
    const bool separate_diagonals = reuse_gapless_buffers
        && std::min(query_length, target_length) <= max_matches
        && std::none_of(workspace.seeds.begin(), workspace.seeds.end(),
            [](const AlignmentSeed& seed) { return seed.has_correspondence; });
    configure_fit_bank(workspace.tm_pose, !separate_diagonals);
    workspace.tm_pose.reuse_gapless_buffers = reuse_gapless_buffers;
    workspace.tm_pose.initial_support_cutoff = initial_support_cutoff;
    workspace.tm_pose.refinement_support_cutoff = refinement_support_cutoff;

    AlignmentOutput output;

    std::vector<PairPoseRecord>& pose_bank = workspace.pose_bank;
    PairPoseIndex& pose_index = workspace.pose_index;
    std::vector<std::size_t>& pending_dp = workspace.pending_dp;
    std::vector<PairCorrespondenceRecord>& correspondence_bank =
        workspace.correspondence_bank;
    PairCorrespondenceIndex& correspondence_index =
        workspace.correspondence_index;
    std::vector<TerminalEvent>& terminal_events = workspace.terminal_events;
    pose_bank.clear();
    pending_dp.clear();
    correspondence_bank.clear();
    terminal_events.clear();
    pose_bank.reserve(std::max<std::size_t>(workspace.seeds.size() * 2, 16));
    pose_index.reset(std::max<std::size_t>(workspace.seeds.size() * 4, 32));
    pending_dp.reserve(workspace.seeds.size());
    correspondence_bank.reserve(128);
    correspondence_index.reset(256);
    terminal_events.reserve(std::max<std::size_t>(
        workspace.seeds.size() * 3, 64
    ));

    bool have_best = false;
    AlignmentState best_state;
    double best_final_score = -std::numeric_limits<double>::infinity();

    const auto add_pose = [&pose_bank, &pose_index, &pending_dp](
        const Pose& pose,
        bool schedule_dp
    ) {
        const PairPoseKey key = pose_key(pose);
        const PairPoseIndex::Lookup existing = pose_index.lookup(
            key, pose_bank
        );
        if (existing.found()) {
            PairPoseRecord& record = pose_bank[existing.index];
            if (schedule_dp && !record.dp_scheduled && !record.dp_evaluated) {
                record.dp_scheduled = true;
                pending_dp.push_back(existing.index);
            }
            return existing.index;
        }
        PairPoseRecord record;
        record.pose = pose;
        record.key = key;
        record.dp_scheduled = schedule_dp;
        const std::size_t index = pose_bank.size();
        pose_bank.push_back(std::move(record));
        pose_index.insert_at(index, existing.slot);
        if (schedule_dp) pending_dp.push_back(index);
        return index;
    };

    const auto add_correspondence = [
        &correspondence_bank,
        &correspondence_index,
        query_length,
        target_length
    ](
        std::uint32_t query_mask,
        std::uint32_t target_mask,
        int matched_length
    ) {
        const std::uint64_t code = correspondence_code(
            query_mask, target_mask, query_length, target_length
        );
        const PairCorrespondenceIndex::Lookup existing =
            correspondence_index.lookup(code, correspondence_bank);
        if (existing.found()) return existing.index;
        PairCorrespondenceRecord record;
        record.query_mask = query_mask;
        record.target_mask = target_mask;
        record.code = code;
        record.matched_length = matched_length;
        const std::size_t index = correspondence_bank.size();
        correspondence_bank.push_back(std::move(record));
        correspondence_index.insert_at(index, existing.slot);
        return index;
    };

    const auto add_parent = [&correspondence_bank, &terminal_events](
        std::size_t correspondence_record_index,
        std::size_t pose_record_index,
        std::uint32_t terminal_event_index
    ) {
        correspondence_bank[correspondence_record_index]
            .parent_poses.attach_terminal(
                pose_record_index, terminal_event_index, terminal_events
            );
    };

    const auto append_terminal = [&terminal_events](
        std::size_t pose_record_index,
        std::size_t correspondence_record_index,
        const PoseRefinementResult* known_evaluation
    ) -> std::uint32_t {
        if (terminal_events.size()
            >= static_cast<std::size_t>(kInvalidTerminalEvent)) {
            throw std::overflow_error("too many terminal events");
        }
        TerminalEvent event;
        event.pose_index = static_cast<std::uint32_t>(pose_record_index);
        event.correspondence_index = static_cast<std::uint32_t>(
            correspondence_record_index
        );
        if (known_evaluation != nullptr) {
            event.raw_score = known_evaluation->score;
            event.score_known = true;
        }
        const std::uint32_t event_index = static_cast<std::uint32_t>(
            terminal_events.size()
        );
        terminal_events.push_back(event);
        return event_index;
    };

    const auto fill_parent_terminal_scores = [&terminal_events](
        const ParentPoseReference& parent,
        double raw_score
    ) {
        std::uint32_t event_index = parent.terminal_event_head;
        while (event_index != kInvalidTerminalEvent) {
            TerminalEvent& event = terminal_events[event_index];
            if (!event.score_known) {
                event.raw_score = raw_score;
                event.score_known = true;
            }
            event_index = event.next_parent_event;
        }
    };

    for (const AlignmentSeed& seed : workspace.seeds) {
        if (
            alignment_mode == AlignmentMode::Gapless
            && seed.has_correspondence
            && (
                seed.matched_length < min_matches
                || seed.matched_length > max_matches
                || !is_contiguous_window_mask(
                    seed.query_mask,
                    query_length,
                    seed.matched_length
                )
                || !is_contiguous_window_mask(
                    seed.target_mask,
                    target_length,
                    seed.matched_length
                )
            )
        ) {
            throw std::invalid_argument(
                "gapless TM-short seed correspondence must contain two "
                "legal contiguous windows"
            );
        }
        Pose pose;
        if (seed.has_pose) {
            pose = seed.pose;
        } else if (seed.has_correspondence) {
            pose = fit_correspondence_pose(
                query,
                target,
                query_length,
                target_length,
                seed.query_mask,
                seed.target_mask,
                seed.matched_length
            );
        } else {
            throw std::runtime_error("TM-short seed has no pose source");
        }
        const std::size_t pose_record_index = add_pose(
            pose, true
        );
        if (seed.has_correspondence) {
            const std::size_t correspondence_record_index = add_correspondence(
                seed.query_mask,
                seed.target_mask,
                seed.matched_length
            );
            const std::uint32_t terminal_event_index = append_terminal(
                pose_record_index,
                correspondence_record_index,
                nullptr
            );
            add_parent(
                correspondence_record_index,
                pose_record_index,
                terminal_event_index
            );
        }
    }

    const auto process_pending_dp = [
        query,
        target,
        query_length,
        target_length,
        alignment_d0,
        gap_open,
        alignment_mode,
        min_matches,
        max_matches,
        &workspace,
        reuse_gapless_buffers,
        &pose_bank,
        &pending_dp,
        &add_correspondence,
        &add_parent,
        &append_terminal
    ]() {
        if (pending_dp.empty()) return;
        std::vector<std::size_t> local_batch;
        std::vector<std::size_t> local_evaluated;
        const bool retain = reuse_gapless_buffers;
        if (!retain) local_batch.swap(pending_dp);
        auto& batch_indices = retain ? pending_dp : local_batch;
        auto& evaluated_indices = retain ? workspace.evaluated_dp : local_evaluated;
        evaluated_indices.clear();
        evaluated_indices.reserve(batch_indices.size());
        workspace.dp_poses.clear();
        workspace.dp_poses.reserve(batch_indices.size());
        for (const std::size_t pose_record_index : batch_indices) {
            PairPoseRecord& record = pose_bank[pose_record_index];
            if (record.dp_evaluated) continue;
            evaluated_indices.push_back(pose_record_index);
            workspace.dp_poses.push_back(record.pose);
        }
        batch_indices.clear();
        if (workspace.dp_poses.empty()) return;
        run_batched_dp(
            query,
            target,
            query_length,
            target_length,
            alignment_d0,
            gap_open,
            alignment_mode,
            min_matches,
            max_matches,
            workspace
        );
        for (std::size_t result_index = 0;
             result_index < evaluated_indices.size();
             ++result_index) {
            const std::size_t pose_record_index =
                evaluated_indices[result_index];
            PairPoseRecord& record = pose_bank[pose_record_index];
            record.dp_evaluated = true;
            record.dp_scheduled = false;
            const DPResult& dp = workspace.dp_results[result_index];
            const std::size_t correspondence_record_index = add_correspondence(
                dp.query_mask,
                dp.target_mask,
                dp.matched_length
            );
            const std::uint32_t terminal_event_index = append_terminal(
                pose_record_index,
                correspondence_record_index,
                nullptr
            );
            add_parent(
                correspondence_record_index,
                pose_record_index,
                terminal_event_index
            );
        }
    };

    process_pending_dp();

    for (int round = 0; round < refinement_iterations; ++round) {
        const std::size_t correspondence_limit = correspondence_bank.size();
        bool expanded_any = false;
        for (std::size_t correspondence_record_index = 0;
             correspondence_record_index < correspondence_limit;
             ++correspondence_record_index) {
            PairCorrespondenceRecord& correspondence =
                correspondence_bank[correspondence_record_index];
            if (correspondence.expanded) continue;
            correspondence.expanded = true;
            expanded_any = true;

            PoseRefinementResult canonical = search_pose_for_correspondence(
                query,
                target,
                query_length,
                target_length,
                correspondence.query_mask,
                correspondence.target_mask,
                correspondence.matched_length,
                resolve_minimum_window(
                    minimum_window, correspondence.matched_length
                ),
                scale_order,
                correspondence_pose_solver,
                workspace.tm_pose
            );

            for (std::size_t parent_index = 0;
                 parent_index < correspondence.parent_poses.size();
                 ++parent_index) {
                const ParentPoseReference& parent_reference =
                    correspondence.parent_poses[parent_index];
                const std::size_t parent_pose_index =
                    parent_reference.pose_index;
                double parent_initial_score =
                    -std::numeric_limits<double>::infinity();
                const PoseRefinementResult parent_refined =
                    refine_correspondence_pose(
                        query,
                        target,
                        query_length,
                        target_length,
                        correspondence.query_mask,
                        correspondence.target_mask,
                        correspondence.matched_length,
                        pose_bank[parent_pose_index].pose,
                        tm_score::kShortScoreD0,
                        static_cast<double>(correspondence.matched_length),
                        workspace.tm_pose,
                        &parent_initial_score
                    );
                fill_parent_terminal_scores(
                    parent_reference, parent_initial_score
                );
                if (pose_result_better(parent_refined, canonical)) {
                    canonical = parent_refined;
                }
            }
            const std::size_t canonical_pose_index = add_pose(
                canonical.pose,
                true
            );
            append_terminal(
                canonical_pose_index,
                correspondence_record_index,
                &canonical
            );
        }

        if (!expanded_any) break;
        process_pending_dp();
    }

    for (TerminalEvent& event : terminal_events) {
        const PairPoseRecord& pose_record = pose_bank[event.pose_index];
        const PairCorrespondenceRecord& correspondence =
            correspondence_bank[event.correspondence_index];
        if (!event.score_known) {
            event.raw_score = evaluate_correspondence_pose(
                query,
                target,
                query_length,
                target_length,
                correspondence.query_mask,
                correspondence.target_mask,
                correspondence.matched_length,
                pose_record.pose,
                tm_score::kShortScoreD0,
                static_cast<double>(correspondence.matched_length),
                workspace.tm_pose
            ).score;
            event.score_known = true;
        }
        const double final_score = tm_score::short_score(
            event.raw_score, correspondence.matched_length
        );
        AlignmentState candidate;
        candidate.pose = pose_record.pose;
        candidate.query_mask = correspondence.query_mask;
        candidate.target_mask = correspondence.target_mask;
        candidate.code = correspondence.code;
        candidate.matched_length = correspondence.matched_length;
        candidate.raw_tm = event.raw_score;
        if (!have_best || final_better(
                final_score, candidate, best_final_score, best_state)) {
            have_best = true;
            best_state = candidate;
            best_final_score = final_score;
        }
    }

    if (!have_best) {
        throw std::runtime_error("TM-short alignment produced no final candidate");
    }
    if (best_state.matched_length < tm_score::kShortMinLength
        || best_state.matched_length > tm_score::kShortMaxLength) {
        throw std::runtime_error(
            "matched length is outside the production TM-short range"
        );
    }

    output.pose = best_state.pose;
    output.query_mask = best_state.query_mask;
    output.target_mask = best_state.target_mask;
    output.code = best_state.code;
    output.matched_length = best_state.matched_length;
    output.tm_short = best_final_score;
    output.raw_tm = best_state.raw_tm;
    output.rmsd = calculate_correspondence_rmsd(
        query,
        target,
        query_length,
        target_length,
        best_state.query_mask,
        best_state.target_mask,
        best_state.matched_length,
        best_state.pose,
        workspace.tm_pose
    );
    return output;
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
