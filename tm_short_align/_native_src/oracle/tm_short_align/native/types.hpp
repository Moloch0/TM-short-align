#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

using Scalar = float;
using ResultScalar = double;
using CoordinateArray = py::array_t<
    Scalar,
    py::array::c_style | py::array::forcecast>;

constexpr int kDtypeContractVersion = 2;
constexpr int kTmShortAlignApiVersion = 31;

struct Pose {
    std::array<ResultScalar, 9> rotation{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};
    std::array<ResultScalar, 3> translation{{0.0, 0.0, 0.0}};
};

enum class PoseInitMode : std::uint8_t {
    Pca,
    Kabsch,
};

enum class ScaleOrder : std::uint8_t {
    CoarseToFine,
    FineToCoarse,
};

enum class CorrespondencePoseSolver : std::uint8_t {
    FullRefine,
    FragmentSearch,
};

enum class AlignmentMode : std::uint8_t {
    Ordered,
    Gapless,
};

enum class MinimumWindowPolicy : std::uint8_t {
    AlwaysTwo,
    AlwaysThree,
    TwoHalf,
};

inline int resolve_minimum_window(
    MinimumWindowPolicy policy,
    int length
) {
    if (policy == MinimumWindowPolicy::AlwaysTwo) return std::min(2, length);
    if (policy == MinimumWindowPolicy::AlwaysThree) return std::min(3, length);
    const int minimum = length <= 11 && length % 2 == 1 ? 2 : 3;
    return std::min(minimum, length);
}

struct AlignmentSeed {
    bool has_pose = false;
    bool has_correspondence = false;
    Pose pose;
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    int matched_length = 0;
    double rank_score = 0.0;
};

struct DPResult {
    double score_sum = -std::numeric_limits<double>::infinity();
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    int matched_length = 0;
};

struct PoseRefinementResult {
    Pose pose;
    double score = -std::numeric_limits<double>::infinity();
};

struct AlignmentState {
    Pose pose;
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    int matched_length = 0;
    double raw_tm = -std::numeric_limits<double>::infinity();
};

struct PairPoseKey {
    std::array<std::uint64_t, 12> words{};
    bool operator==(const PairPoseKey& other) const {
        return words == other.words;
    }
};

struct PairPoseKeyHash {
    std::size_t operator()(const PairPoseKey& key) const {
        std::size_t hash = static_cast<std::size_t>(1469598103934665603ULL);
        for (const std::uint64_t word : key.words) {
            hash ^= static_cast<std::size_t>(word);
            hash *= static_cast<std::size_t>(1099511628211ULL);
        }
        return hash;
    }
};

struct PairPoseRecord {
    Pose pose;
    PairPoseKey key;
    bool dp_scheduled = false;
    bool dp_evaluated = false;
};

constexpr std::uint32_t kInvalidTerminalEvent =
    std::numeric_limits<std::uint32_t>::max();

struct TerminalEvent {
    std::uint32_t pose_index = 0;
    std::uint32_t correspondence_index = 0;
    std::uint32_t next_parent_event = kInvalidTerminalEvent;
    double raw_score = -std::numeric_limits<double>::infinity();
    bool score_known = false;
};

struct ParentPoseReference {
    std::uint32_t pose_index = 0;
    std::uint32_t terminal_event_head = kInvalidTerminalEvent;
};

struct ParentPoseReferences {
    std::array<ParentPoseReference, 4> inline_values{};
    std::uint8_t inline_size = 0;
    std::vector<ParentPoseReference> overflow;

    void clear() {
        inline_size = 0;
        overflow.clear();
    }

    std::size_t size() const {
        return static_cast<std::size_t>(inline_size) + overflow.size();
    }

    const ParentPoseReference& operator[](std::size_t index) const {
        return index < inline_size
            ? inline_values[index]
            : overflow[index - inline_size];
    }

    ParentPoseReference& mutable_at(std::size_t index) {
        return index < inline_size
            ? inline_values[index]
            : overflow[index - inline_size];
    }

    void attach_terminal(
        std::size_t pose_index,
        std::uint32_t terminal_event_index,
        std::vector<TerminalEvent>& events
    ) {
        const std::uint32_t compact = static_cast<std::uint32_t>(pose_index);
        for (std::size_t index = 0; index < size(); ++index) {
            ParentPoseReference& reference = mutable_at(index);
            if (reference.pose_index != compact) continue;
            if (terminal_event_index == kInvalidTerminalEvent) return;
            events[terminal_event_index].next_parent_event =
                reference.terminal_event_head;
            reference.terminal_event_head = terminal_event_index;
            return;
        }
        const ParentPoseReference reference{
            compact, terminal_event_index
        };
        if (inline_size < inline_values.size()) {
            inline_values[inline_size++] = reference;
        } else {
            overflow.push_back(reference);
        }
    }
};

struct PairCorrespondenceRecord {
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    int matched_length = 0;
    ParentPoseReferences parent_poses;
    bool expanded = false;
};

class PairPoseIndex {
public:
    struct Lookup {
        std::size_t index = std::numeric_limits<std::size_t>::max();
        std::uint32_t slot = 0U;
        bool found() const {
            return index != std::numeric_limits<std::size_t>::max();
        }
    };

    void reset(std::size_t expected_size) {
        size_ = 0;
        std::size_t table_size = 8;
        while (table_size < expected_size * 2) table_size <<= 1;
        if (indices_.size() != table_size) {
            indices_.resize(table_size);
            generations_.assign(table_size, 0U);
            generation_ = 1U;
        } else {
            advance_generation();
        }
        mask_ = table_size - 1;
    }

    Lookup lookup(
        const PairPoseKey& key,
        const std::vector<PairPoseRecord>& records
    ) {
        ensure_capacity(records);
        std::size_t slot = PairPoseKeyHash{}(key) & mask_;
        while (generations_[slot] == generation_) {
            const std::size_t index = indices_[slot];
            if (records[index].key == key) {
                return {index, static_cast<std::uint32_t>(slot)};
            }
            slot = (slot + 1) & mask_;
        }
        return {
            std::numeric_limits<std::size_t>::max(),
            static_cast<std::uint32_t>(slot)
        };
    }

    void insert_at(std::size_t index, std::uint32_t slot) {
        indices_[slot] = static_cast<std::uint32_t>(index);
        generations_[slot] = generation_;
        ++size_;
    }

private:
    void advance_generation() {
        ++generation_;
        if (generation_ == 0U) {
            std::fill(generations_.begin(), generations_.end(), 0U);
            generation_ = 1U;
        }
    }

    void ensure_capacity(const std::vector<PairPoseRecord>& records) {
        if (indices_.empty()) reset(16);
        if ((size_ + 1) * 10 <= indices_.size() * 7) return;
        const std::size_t table_size = indices_.size() * 2;
        indices_.resize(table_size);
        generations_.assign(table_size, 0U);
        generation_ = 1U;
        mask_ = table_size - 1;
        size_ = records.size();
        for (std::size_t index = 0; index < records.size(); ++index) {
            std::size_t slot = PairPoseKeyHash{}(records[index].key) & mask_;
            while (generations_[slot] == generation_) {
                slot = (slot + 1) & mask_;
            }
            indices_[slot] = static_cast<std::uint32_t>(index);
            generations_[slot] = generation_;
        }
    }

    std::vector<std::uint32_t> indices_;
    std::vector<std::uint32_t> generations_;
    std::uint32_t generation_ = 0U;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

class PairCorrespondenceIndex {
public:
    using Lookup = PairPoseIndex::Lookup;

    void reset(std::size_t expected_size) {
        size_ = 0;
        std::size_t table_size = 8;
        while (table_size < expected_size * 2) table_size <<= 1;
        if (indices_.size() != table_size) {
            indices_.resize(table_size);
            generations_.assign(table_size, 0U);
            generation_ = 1U;
        } else {
            advance_generation();
        }
        mask_ = table_size - 1;
    }

    Lookup lookup(
        std::uint64_t key,
        const std::vector<PairCorrespondenceRecord>& records
    ) {
        ensure_capacity(records);
        std::size_t slot = hash_key(key) & mask_;
        while (generations_[slot] == generation_) {
            const std::size_t index = indices_[slot];
            if (records[index].code == key) {
                return {index, static_cast<std::uint32_t>(slot)};
            }
            slot = (slot + 1) & mask_;
        }
        return {
            std::numeric_limits<std::size_t>::max(),
            static_cast<std::uint32_t>(slot)
        };
    }

    void insert_at(std::size_t index, std::uint32_t slot) {
        indices_[slot] = static_cast<std::uint32_t>(index);
        generations_[slot] = generation_;
        ++size_;
    }

private:
    static std::size_t hash_key(std::uint64_t value) {
        value ^= value >> 30;
        value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27;
        value *= 0x94d049bb133111ebULL;
        value ^= value >> 31;
        return static_cast<std::size_t>(value);
    }

    void advance_generation() {
        ++generation_;
        if (generation_ == 0U) {
            std::fill(generations_.begin(), generations_.end(), 0U);
            generation_ = 1U;
        }
    }

    void ensure_capacity(
        const std::vector<PairCorrespondenceRecord>& records
    ) {
        if (indices_.empty()) reset(128);
        if ((size_ + 1) * 10 <= indices_.size() * 7) return;
        const std::size_t table_size = indices_.size() * 2;
        indices_.resize(table_size);
        generations_.assign(table_size, 0U);
        generation_ = 1U;
        mask_ = table_size - 1;
        size_ = records.size();
        for (std::size_t index = 0; index < records.size(); ++index) {
            std::size_t slot = hash_key(records[index].code) & mask_;
            while (generations_[slot] == generation_) {
                slot = (slot + 1) & mask_;
            }
            indices_[slot] = static_cast<std::uint32_t>(index);
            generations_[slot] = generation_;
        }
    }

    std::vector<std::uint32_t> indices_;
    std::vector<std::uint32_t> generations_;
    std::uint32_t generation_ = 0U;
    std::size_t mask_ = 0;
    std::size_t size_ = 0;
};

struct AlignmentOutput {
    Pose pose;
    std::uint32_t query_mask = 0;
    std::uint32_t target_mask = 0;
    std::uint64_t code = 0;
    int matched_length = 0;
    double tm_short = -std::numeric_limits<double>::infinity();
    double raw_tm = -std::numeric_limits<double>::infinity();
    double rmsd = std::numeric_limits<double>::infinity();
};

struct DPTopologyStateOp {
    std::uint16_t state = 0;
    std::uint16_t previous_state = 0;
    std::uint16_t up_state = 0;
    std::uint16_t left_state = 0;
    std::uint16_t weight_position = 0;
    std::uint64_t match_lex_bit = 0;
    std::uint8_t sources = 0;
};

struct DPTopologyLayer {
    std::uint16_t operation_begin = 0;
    std::uint16_t operation_end = 0;
    std::uint16_t terminal_state = 0;
    std::uint8_t matched_length = 0;
    bool has_terminal = false;
};

struct DPTopologyPlan {
    int query_length = 0;
    int target_length = 0;
    int min_matches = 0;
    int max_matches = 0;
    int deletion_columns = 0;
    std::size_t compact_plane = 0;
    std::size_t weight_positions = 0;
    std::array<std::size_t, 33> weight_row_offsets{};
    std::array<int, 32> weight_first_target{};
    std::array<int, 32> weight_target_end{};
    std::vector<DPTopologyStateOp> operations;
    std::vector<DPTopologyLayer> layers;
};

struct GaplessTopologyPlan {
    int query_length = 0;
    int target_length = 0;
    int min_matches = 0;
    int max_matches = 0;
    int minimum_diagonal = 0;
    int diagonal_count = 0;
    std::size_t ring_positions = 0;
    std::array<int, 32> row_first_target{};
    std::array<int, 32> row_target_end{};
    std::array<int, 64> diagonal_query_start{};
    std::array<int, 64> diagonal_target_start{};
    std::array<int, 64> diagonal_length{};
    std::array<int, 64> diagonal_ring_offset{};
};

struct BatchedDPWorkspace {
    std::vector<ResultScalar> aligned;
    std::vector<ResultScalar> pose_parameters;
    std::vector<double> weights;
    std::vector<double> diagonal_sums;
    std::vector<double> diagonal_ring;
    std::array<std::size_t, 33> weight_row_offsets{};
    std::array<int, 32> weight_first_target{};
    std::vector<double> previous_match_score;
    std::vector<double> previous_gap_score;
    std::vector<double> current_match_score;
    std::vector<double> current_gap_score;
    std::vector<std::uint64_t> previous_match_lex_key;
    std::vector<std::uint64_t> current_match_lex_key;
    std::vector<std::uint32_t> previous_match_query_mask;
    std::vector<std::uint32_t> previous_match_target_mask;
    std::vector<std::uint32_t> previous_gap_query_mask;
    std::vector<std::uint32_t> previous_gap_target_mask;
    std::vector<std::uint32_t> current_match_query_mask;
    std::vector<std::uint32_t> current_match_target_mask;
    std::vector<std::uint32_t> current_gap_query_mask;
    std::vector<std::uint32_t> current_gap_target_mask;
    std::vector<double> best_score;
    std::vector<std::uint64_t> best_lex_key;
    std::vector<std::uint32_t> best_query_mask;
    std::vector<std::uint32_t> best_target_mask;
    std::vector<int> best_matched_length;
    DPTopologyPlan topology_plan;
    bool topology_plan_valid = false;
    GaplessTopologyPlan gapless_topology_plan;
    bool gapless_topology_plan_valid = false;
};

struct TMPoseWorkspace {
    std::vector<double> coordinates;
    std::vector<int> query_indices;
    std::vector<int> target_indices;
    std::shared_ptr<void> short_search_workspace;
    std::shared_ptr<void> fit_bank;
    bool use_fit_bank = false;
    bool reuse_gapless_buffers = false;
    double initial_support_cutoff = 0.5;
    double refinement_support_cutoff = 0.75;
};

struct PairWorkspace {
    BatchedDPWorkspace batched_dp;
    TMPoseWorkspace tm_pose;
    std::vector<AlignmentSeed> seeds;
    std::vector<Pose> dp_poses;
    std::vector<DPResult> dp_results;
    std::vector<PairPoseRecord> pose_bank;
    PairPoseIndex pose_index;
    std::vector<std::size_t> pending_dp;
    std::vector<std::size_t> evaluated_dp;
    std::vector<PairCorrespondenceRecord> correspondence_bank;
    PairCorrespondenceIndex correspondence_index;
    std::vector<TerminalEvent> terminal_events;
};

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
