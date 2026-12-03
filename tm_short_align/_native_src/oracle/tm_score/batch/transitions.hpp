#pragma once

#include "../search/support.hpp"
#include <cstddef>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace batch_detail {

using namespace detail;

struct BatchSupportSnapshot {
    std::size_t word_count = 0;
    unsigned long long inline_word = 0;
    std::vector<unsigned long long> dynamic_words;

    void assign(const TMSupportKey& support) {
        word_count = support.word_count;
        if (word_count == 1) {
            inline_word = support[0];
            dynamic_words.clear();
            return;
        }
        dynamic_words.assign(support.data(), support.data() + word_count);
    }

    bool equals(const TMSupportKey& support) const {
        if (word_count != support.word_count) return false;
        if (word_count == 1) return inline_word == support[0];
        for (std::size_t word = 0; word < word_count; ++word) {
            if (dynamic_words[word] != support[word]) return false;
        }
        return true;
    }

    void restore(TMSupportKey& support) const {
        if (word_count == 1) {
            support[0] = inline_word;
            return;
        }
        for (std::size_t word = 0; word < word_count; ++word)
            support[word] = dynamic_words[word];
    }
};

struct BatchScoreTransition {
    BatchSupportSnapshot next_support;
    TMSearchMoments next_moments;
    double score;
    std::size_t last_seed;
};

template <typename Transition>
class BatchTransitionCache {
public:
    void reset(std::size_t words, std::size_t expected_size) {
        single_word_ = words == 1;
        keys_.clear();
        transitions_.clear();
        general_cache_.clear();
        if (single_word_) {
            keys_.reserve(expected_size);
            transitions_.reserve(expected_size);
            single_word_hashed_ = expected_size > 64;
            if (!single_word_hashed_) return;
            std::size_t table_size = 8;
            while (table_size < expected_size * 2) table_size <<= 1;
            if (slot_indices_.size() != table_size) {
                slot_indices_.resize(table_size);
                slot_generations_.assign(table_size, 0);
                generation_ = 1;
            } else {
                ++generation_;
                if (generation_ == 0) {
                    std::fill(slot_generations_.begin(),
                              slot_generations_.end(), 0);
                    generation_ = 1;
                }
            }
            slot_mask_ = table_size - 1;
        } else {
            general_cache_.reserve(expected_size);
        }
    }

    Transition* find(const TMSupportKey& support) {
        if (single_word_) {
            const unsigned long long key = support[0];
            if (!single_word_hashed_) {
                for (std::size_t index = keys_.size(); index > 0; --index) {
                    if (keys_[index - 1] == key)
                        return &transitions_[index - 1];
                }
                return NULL;
            }
            std::size_t slot = hash_single_word(key) & slot_mask_;
            while (slot_generations_[slot] == generation_) {
                const std::size_t index = slot_indices_[slot];
                if (keys_[index] == key) return &transitions_[index];
                slot = (slot + 1) & slot_mask_;
            }
            return NULL;
        }
        typename std::unordered_map<TMSupportKey, Transition,
            TMSupportHash>::iterator found = general_cache_.find(support);
        return found == general_cache_.end() ? NULL : &found->second;
    }

    Transition& insert(const TMSupportKey& support) {
        if (single_word_) {
            const unsigned long long key = support[0];
            if (!single_word_hashed_) {
                keys_.push_back(key);
                transitions_.emplace_back();
                return transitions_.back();
            }
            if ((keys_.size() + 1) * 10 > slot_indices_.size() * 7)
                rehash_single_word(slot_indices_.size() * 2);
            std::size_t slot = hash_single_word(key) & slot_mask_;
            while (slot_generations_[slot] == generation_)
                slot = (slot + 1) & slot_mask_;
            const std::size_t index = keys_.size();
            keys_.push_back(key);
            transitions_.emplace_back();
            slot_indices_[slot] = index;
            slot_generations_[slot] = generation_;
            return transitions_.back();
        }
        return general_cache_.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(support),
            std::forward_as_tuple()
        ).first->second;
    }

private:
    static std::size_t hash_single_word(unsigned long long key) {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return static_cast<std::size_t>(key);
    }

    void rehash_single_word(std::size_t table_size) {
        slot_indices_.resize(table_size);
        slot_generations_.assign(table_size, 0);
        generation_ = 1;
        slot_mask_ = table_size - 1;
        for (std::size_t index = 0; index < keys_.size(); ++index) {
            std::size_t slot =
                hash_single_word(keys_[index]) & slot_mask_;
            while (slot_generations_[slot] == generation_)
                slot = (slot + 1) & slot_mask_;
            slot_indices_[slot] = index;
            slot_generations_[slot] = generation_;
        }
    }

    bool single_word_ = false;
    bool single_word_hashed_ = false;
    std::vector<unsigned long long> keys_;
    std::vector<Transition> transitions_;
    std::vector<std::size_t> slot_indices_;
    std::vector<std::uint32_t> slot_generations_;
    std::uint32_t generation_ = 0;
    std::size_t slot_mask_ = 0;
    std::unordered_map<TMSupportKey, Transition, TMSupportHash>
        general_cache_;
};

inline void restore_batch_transition_pose(const BatchScoreTransition&, double[3],
                                   double[3][3]) {}

inline void restore_batch_transition_pose(const TMSearchTransition& transition,
                                   double t[3], double u[3][3]) {
    copy_TMSearchPose(transition, t, u);
}

inline void save_batch_transition_pose(BatchScoreTransition&, const double[3],
                                const double[3][3]) {}

inline void save_batch_transition_pose(TMSearchTransition& transition,
                                const double t[3], const double u[3][3]) {
    save_TMSearchPose(transition, t, u);
}

inline void clear_batch_transition_extra(BatchScoreTransition&) {}

inline void clear_batch_transition_extra(TMSearchTransition& transition) {
    transition.maxsub = 0.0;
    for (int metric = 0; metric < 5; ++metric)
        transition.GDT_list[metric] = 0.0;
}

inline bool batch_transition_support_equals(const BatchScoreTransition& transition,
                                     const TMSupportKey& support) {
    return transition.next_support.equals(support);
}

inline bool batch_transition_support_equals(const TMSearchTransition& transition,
                                     const TMSupportKey& support) {
    return transition.next_support == support;
}

inline void restore_batch_transition_support(const BatchScoreTransition& transition,
                                      TMSupportKey& support) {
    transition.next_support.restore(support);
}

inline void restore_batch_transition_support(const TMSearchTransition& transition,
                                      TMSupportKey& support) {
    support = transition.next_support;
}

inline void save_batch_transition_support(BatchScoreTransition& transition,
                                   const TMSupportKey& support) {
    transition.next_support.assign(support);
}

inline void save_batch_transition_support(TMSearchTransition& transition,
                                   const TMSupportKey& support) {
    transition.next_support = support;
}

}  // namespace batch_detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
