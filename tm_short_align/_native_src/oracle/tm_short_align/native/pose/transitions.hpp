#pragma once

#include "../types.hpp"
#include "../../../tm_score/search/rigid_fit.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

using tm_score::detail::TMSearchMoments;

struct SupportEvaluation {
    double score = -1.0;
    std::uint32_t support_mask = 0;
    TMSearchMoments moments;
};

struct ShortSearchTransition {
    std::uint32_t next_support = 0U;
    TMSearchMoments next_moments;
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    double score = -1.0;
    std::size_t last_seed = 0;
};

class ShortTransitionCache {
public:
    struct Lookup {
        ShortSearchTransition* value = nullptr;
        std::uint32_t slot = 0U;
    };

    void reset(std::size_t expected_size) {
        keys_.clear();
        transitions_.clear();
        if (keys_.capacity() < expected_size) {
            keys_.reserve(expected_size);
            transitions_.reserve(expected_size);
        }
        std::size_t table_size = 8;
        while (table_size < expected_size * 2) {
            table_size <<= 1;
        }
        if (slot_indices_.size() != table_size) {
            slot_indices_.resize(table_size);
            slot_generations_.assign(table_size, 0U);
            generation_ = 1U;
        } else {
            ++generation_;
            if (generation_ == 0U) {
                std::fill(
                    slot_generations_.begin(),
                    slot_generations_.end(),
                    0U
                );
                generation_ = 1U;
            }
        }
        slot_mask_ = table_size - 1;
    }

    Lookup lookup(std::uint32_t key) {
        if ((keys_.size() + 1) * 10 > slot_indices_.size() * 7) {
            rehash(slot_indices_.size() * 2);
        }
        std::size_t slot = hash_key(key) & slot_mask_;
        while (slot_generations_[slot] == generation_) {
            const std::uint32_t index = slot_indices_[slot];
            if (keys_[index] == key) {
                return {&transitions_[index], static_cast<std::uint32_t>(slot)};
            }
            slot = (slot + 1) & slot_mask_;
        }
        return {nullptr, static_cast<std::uint32_t>(slot)};
    }

    ShortSearchTransition& insert_at(std::uint32_t key, std::uint32_t slot) {
        const std::uint32_t index = static_cast<std::uint32_t>(keys_.size());
        keys_.push_back(key);
        transitions_.emplace_back();
        slot_indices_[slot] = index;
        slot_generations_[slot] = generation_;
        return transitions_.back();
    }

private:
    static std::size_t hash_key(std::uint32_t key) {
        std::uint64_t value = key;
        value ^= value >> 16;
        value *= 0x7feb352dULL;
        value ^= value >> 15;
        value *= 0x846ca68bULL;
        value ^= value >> 16;
        return static_cast<std::size_t>(value);
    }

    void rehash(std::size_t table_size) {
        slot_indices_.resize(table_size);
        slot_generations_.assign(table_size, 0U);
        generation_ = 1U;
        slot_mask_ = table_size - 1;
        for (std::size_t index = 0; index < keys_.size(); ++index) {
            std::size_t slot = hash_key(keys_[index]) & slot_mask_;
            while (slot_generations_[slot] == generation_) {
                slot = (slot + 1) & slot_mask_;
            }
            slot_indices_[slot] = index;
            slot_generations_[slot] = generation_;
        }
    }

    std::vector<std::uint32_t> keys_;
    std::vector<ShortSearchTransition> transitions_;
    std::vector<std::uint32_t> slot_indices_;
    std::vector<std::uint32_t> slot_generations_;
    std::uint32_t generation_ = 0U;
    std::size_t slot_mask_ = 0;
};

struct ParentTransition {
    Pose candidate_pose;
    SupportEvaluation candidate;
    bool valid = false;
};

class ParentTransitionCache {
public:
    struct Lookup {
        const ParentTransition* value = nullptr;
        std::uint32_t slot = 0U;
    };

    void reset(std::size_t expected_size, bool retain_capacity = false) {
        keys_.clear();
        transitions_.clear();
        retain_capacity_ = retain_capacity;
        if (keys_.capacity() < expected_size) {
            keys_.reserve(expected_size);
            transitions_.reserve(expected_size);
        }
        std::size_t table_size = 8;
        while (table_size < expected_size * 2) table_size <<= 1;
        if (retain_capacity) table_size = std::max(table_size, slots_.size());
        if (slots_.size() != table_size) {
            slots_.resize(table_size);
            generations_.assign(table_size, 0U);
            generation_ = 1U;
        } else {
            ++generation_;
            if (generation_ == 0U) {
                std::fill(generations_.begin(), generations_.end(), 0U);
                generation_ = 1U;
            }
        }
        slot_mask_ = table_size - 1;
    }

    Lookup lookup(std::uint32_t key) {
        if (slots_.empty()) reset(16);
        if (!retain_capacity_ && needs_growth()) {
            rehash(slots_.size() * 2);
        }
        std::size_t slot = hash_key(key) & slot_mask_;
        while (generations_[slot] == generation_) {
            const std::size_t index = slots_[slot];
            if (keys_[index] == key) {
                return {
                    &transitions_[index], static_cast<std::uint32_t>(slot)
                };
            }
            slot = (slot + 1) & slot_mask_;
        }
        return {nullptr, static_cast<std::uint32_t>(slot)};
    }

    ParentTransition& insert_at(std::uint32_t key, std::uint32_t slot) {
        if (retain_capacity_ && needs_growth()) {
            rehash(slots_.size() * 2);
            slot = lookup(key).slot;
        }
        const std::size_t index = keys_.size();
        keys_.push_back(key);
        transitions_.emplace_back();
        slots_[slot] = static_cast<std::uint32_t>(index);
        generations_[slot] = generation_;
        return transitions_.back();
    }

private:
    bool needs_growth() const {
        return (keys_.size() + 1) * 10 > slots_.size() * 7;
    }

    static std::size_t hash_key(std::uint32_t key) {
        std::uint64_t value = key;
        value ^= value >> 16;
        value *= 0x7feb352dULL;
        value ^= value >> 15;
        value *= 0x846ca68bULL;
        value ^= value >> 16;
        return static_cast<std::size_t>(value);
    }

    void rehash(std::size_t table_size) {
        slots_.resize(table_size);
        generations_.assign(table_size, 0U);
        generation_ = 1U;
        slot_mask_ = table_size - 1;
        for (std::size_t index = 0; index < keys_.size(); ++index) {
            std::size_t slot = hash_key(keys_[index]) & slot_mask_;
            while (generations_[slot] == generation_) {
                slot = (slot + 1) & slot_mask_;
            }
            slots_[slot] = static_cast<std::uint32_t>(index);
            generations_[slot] = generation_;
        }
    }

    std::vector<std::uint32_t> keys_;
    std::vector<ParentTransition> transitions_;
    std::vector<std::uint32_t> slots_;
    std::vector<std::uint32_t> generations_;
    std::uint32_t generation_ = 0U;
    std::size_t slot_mask_ = 0;
    bool retain_capacity_ = false;
};

inline void copy_short_pose(
    const ShortSearchTransition& transition,
    double translation[3],
    double rotation[3][3]
) {
    for (int row = 0; row < 3; ++row) {
        translation[row] = transition.translation[row];
        for (int column = 0; column < 3; ++column) {
            rotation[row][column] = transition.rotation[row][column];
        }
    }
}

inline void save_short_pose(
    ShortSearchTransition& transition,
    const double translation[3],
    const double rotation[3][3]
) {
    for (int row = 0; row < 3; ++row) {
        transition.translation[row] = translation[row];
        for (int column = 0; column < 3; ++column) {
            transition.rotation[row][column] = rotation[row][column];
        }
    }
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
