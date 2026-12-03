#pragma once

#include "fit_mode.hpp"
#include "geometry.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace pose_detail {

struct FitBankPose {
    double translation[3]{};
    double rotation[3][3]{};
    bool valid = true;
};

class RoundLocalFitBank {
public:
    struct Lookup {
        const FitBankPose* value = nullptr;
        std::uint32_t slot = 0U;
    };

    void reset_round() {
        for (auto& table : tables_) table.reset_round();
    }

    Lookup lookup(
        std::uint64_t key,
        DiagnosticFitMode mode
    ) {
        return tables_[static_cast<std::size_t>(mode)].lookup(key);
    }

    void insert_at(
        std::uint64_t key,
        DiagnosticFitMode mode,
        std::uint32_t slot,
        const FitBankPose& pose
    ) {
        tables_[static_cast<std::size_t>(mode)].insert_at(key, slot, pose);
    }

private:
    class Table {
    public:
        void reset_round() {
            dense_keys_.clear();
            dense_poses_.clear();
            if (slot_indices_.empty()) {
                reallocate(kInitialCapacity);
                return;
            }
            ++generation_;
            if (generation_ == 0) {
                std::fill(generations_.begin(), generations_.end(), 0U);
                generation_ = 1U;
            }
        }

        Lookup lookup(std::uint64_t key) {
            if (slot_indices_.empty()) reallocate(kInitialCapacity);
            if ((dense_keys_.size() + 1) * 10
                > slot_indices_.size() * 7) {
                rehash(slot_indices_.size() * 2);
            }
            std::size_t slot = hash_key(key) & slot_mask_;
            while (generations_[slot] == generation_) {
                const std::size_t index = slot_indices_[slot];
                if (dense_keys_[index] == key) {
                    return {
                        &dense_poses_[index],
                        static_cast<std::uint32_t>(slot)
                    };
                }
                slot = (slot + 1) & slot_mask_;
            }
            return {nullptr, static_cast<std::uint32_t>(slot)};
        }

        void insert_at(
            std::uint64_t key,
            std::uint32_t slot,
            const FitBankPose& pose
        ) {
            const std::size_t index = dense_keys_.size();
            dense_keys_.push_back(key);
            dense_poses_.push_back(pose);
            slot_indices_[slot] = static_cast<std::uint32_t>(index);
            generations_[slot] = generation_;
        }

    private:
        static constexpr std::size_t kInitialCapacity = 2048;

        static std::size_t hash_key(std::uint64_t value) {
            value ^= value >> 30;
            value *= 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 27;
            value *= 0x94d049bb133111ebULL;
            value ^= value >> 31;
            return static_cast<std::size_t>(value);
        }

        void reallocate(std::size_t capacity) {
            slot_indices_.resize(capacity);
            generations_.assign(capacity, 0U);
            generation_ = 1U;
            slot_mask_ = capacity - 1;
            dense_keys_.reserve(capacity * 7 / 10);
            dense_poses_.reserve(capacity * 7 / 10);
        }

        void rehash(std::size_t capacity) {
            slot_indices_.resize(capacity);
            generations_.assign(capacity, 0U);
            generation_ = 1U;
            slot_mask_ = capacity - 1;
            for (std::size_t index = 0; index < dense_keys_.size(); ++index) {
                std::size_t slot = hash_key(dense_keys_[index]) & slot_mask_;
                while (generations_[slot] == generation_) {
                    slot = (slot + 1) & slot_mask_;
                }
                slot_indices_[slot] = static_cast<std::uint32_t>(index);
                generations_[slot] = generation_;
            }
            dense_keys_.reserve(capacity * 7 / 10);
            dense_poses_.reserve(capacity * 7 / 10);
        }

        std::vector<std::uint64_t> dense_keys_;
        std::vector<FitBankPose> dense_poses_;
        std::vector<std::uint32_t> slot_indices_;
        std::vector<std::uint32_t> generations_;
        std::uint32_t generation_ = 0;
        std::size_t slot_mask_ = 0;
    };

    std::array<Table, 4> tables_;
};

inline RoundLocalFitBank& round_local_fit_bank(TMPoseWorkspace& workspace) {
    if (!workspace.fit_bank) {
        workspace.fit_bank = std::make_shared<RoundLocalFitBank>();
    }
    return *static_cast<RoundLocalFitBank*>(workspace.fit_bank.get());
}

inline FitBankPose make_fit_bank_pose(
    const double translation[3],
    const double rotation[3][3],
    bool valid
) {
    FitBankPose result;
    result.valid = valid;
    for (int row = 0; row < 3; ++row) {
        result.translation[row] = translation[row];
        for (int column = 0; column < 3; ++column) {
            result.rotation[row][column] = rotation[row][column];
        }
    }
    return result;
}

inline void copy_fit_bank_pose(
    const FitBankPose& source,
    double translation[3],
    double rotation[3][3]
) {
    for (int row = 0; row < 3; ++row) {
        translation[row] = source.translation[row];
        for (int column = 0; column < 3; ++column) {
            rotation[row][column] = source.rotation[row][column];
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("bmi2")))
inline std::uint32_t pdep_rank_subset(
    std::uint32_t rank_mask,
    std::uint32_t correspondence_mask
) {
    return _pdep_u32(rank_mask, correspondence_mask);
}
#endif

inline std::uint64_t fit_bank_key(
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    std::uint32_t rank_mask
) {
    std::uint32_t subset_query = 0U;
    std::uint32_t subset_target = 0U;
#if defined(__x86_64__) || defined(__i386__)
    static const bool have_bmi2 = __builtin_cpu_supports("bmi2");
    if (have_bmi2) {
        subset_query = pdep_rank_subset(rank_mask, query_mask);
        subset_target = pdep_rank_subset(rank_mask, target_mask);
    } else
#endif
    {
        rank_subset_masks(
            query_mask,
            target_mask,
            rank_mask,
            subset_query,
            subset_target
        );
    }
    return (static_cast<std::uint64_t>(subset_query) << 32)
        | subset_target;
}

inline bool fit_bank_hardware_supported() {
#if defined(__x86_64__) || defined(__i386__)
    static const bool have_bmi2 = __builtin_cpu_supports("bmi2");
    return have_bmi2;
#else
    return false;
#endif
}

}  // namespace pose_detail
}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
