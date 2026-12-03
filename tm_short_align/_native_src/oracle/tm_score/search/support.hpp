/* TM-score: superposition of two protein structures by assuming
 * correspondence between residues with the same residue number and identify
 * the best superposition with the highest TM-score. Please report issues
 * to zhanglab@zhanggroup.org
 *
 * References to cite:
 * Y Zhang, J Skolnick. Proteins, 57:702-10 (2004)
 *
 * DISCLAIMER:
 *  Permission to use, copy, modify, and distribute the Software for any
 *  purpose, with or without fee, is hereby granted, provided that the
 *  notices on the head, the reference information, and this copyright
 *  notice appear in all copies or substantial portions of the Software.
 *  It is provided "as is" without express or implied warranty.
 */

#pragma once

#include "rigid_fit.hpp"
#include <cstddef>
#include <utility>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

struct TMSupportKey
{
    static const std::size_t inline_word_capacity = 8;
    std::size_t word_count;
    unsigned long long inline_words[inline_word_capacity];
    std::vector<unsigned long long> dynamic_words;
    mutable std::size_t cached_hash;
    mutable bool hash_valid;

    TMSupportKey() : word_count(0), cached_hash(0), hash_valid(false)
    {
    }

    explicit TMSupportKey(std::size_t words) : word_count(words), cached_hash(0),
        hash_valid(false)
    {
        if (word_count > inline_word_capacity)
            dynamic_words.assign(word_count, 0);
        else
            for (std::size_t i = 0; i < word_count; i++) inline_words[i] = 0;
    }

    TMSupportKey(const TMSupportKey &other) : word_count(other.word_count),
        cached_hash(other.cached_hash), hash_valid(other.hash_valid)
    {
        if (uses_dynamic_storage()) dynamic_words = other.dynamic_words;
        else
            for (std::size_t i = 0; i < word_count; i++)
                inline_words[i] = other.inline_words[i];
    }

    TMSupportKey &operator=(const TMSupportKey &other)
    {
        if (this == &other) return *this;
        word_count = other.word_count;
        cached_hash = other.cached_hash;
        hash_valid = other.hash_valid;
        if (uses_dynamic_storage()) dynamic_words = other.dynamic_words;
        else
        {
            dynamic_words.clear();
            for (std::size_t i = 0; i < word_count; i++)
                inline_words[i] = other.inline_words[i];
        }
        return *this;
    }

    TMSupportKey(TMSupportKey &&other) : word_count(other.word_count),
        cached_hash(other.cached_hash), hash_valid(other.hash_valid)
    {
        if (uses_dynamic_storage()) dynamic_words.swap(other.dynamic_words);
        else
            for (std::size_t i = 0; i < word_count; i++)
                inline_words[i] = other.inline_words[i];
        other.word_count = 0;
        other.hash_valid = false;
    }

    TMSupportKey &operator=(TMSupportKey &&other)
    {
        if (this == &other) return *this;
        word_count = other.word_count;
        cached_hash = other.cached_hash;
        hash_valid = other.hash_valid;
        if (uses_dynamic_storage())
        {
            dynamic_words.clear();
            dynamic_words.swap(other.dynamic_words);
        }
        else
        {
            dynamic_words.clear();
            for (std::size_t i = 0; i < word_count; i++)
                inline_words[i] = other.inline_words[i];
        }
        other.word_count = 0;
        other.hash_valid = false;
        return *this;
    }

    bool uses_dynamic_storage() const
    {
        return word_count > inline_word_capacity;
    }

    unsigned long long *data()
    {
        return uses_dynamic_storage() ? &dynamic_words[0] : inline_words;
    }

    const unsigned long long *data() const
    {
        return uses_dynamic_storage() ? &dynamic_words[0] : inline_words;
    }

    void clear()
    {
        unsigned long long *words = data();
        for (std::size_t i = 0; i < word_count; i++) words[i] = 0;
        hash_valid = false;
    }

    unsigned long long &operator[](std::size_t index)
    {
        hash_valid = false;
        return data()[index];
    }

    const unsigned long long &operator[](std::size_t index) const
    {
        return data()[index];
    }

    void swap(TMSupportKey &other)
    {
        if (word_count == other.word_count)
        {
            if (uses_dynamic_storage()) dynamic_words.swap(other.dynamic_words);
            else
                for (std::size_t i = 0; i < word_count; i++)
                    std::swap(inline_words[i], other.inline_words[i]);
            std::swap(cached_hash, other.cached_hash);
            std::swap(hash_valid, other.hash_valid);
            return;
        }
        TMSupportKey temporary(*this);
        *this = other;
        other = temporary;
    }

    bool operator==(const TMSupportKey &other) const
    {
        if (word_count != other.word_count) return false;
        const unsigned long long *left = data();
        const unsigned long long *right = other.data();
        for (std::size_t i = 0; i < word_count; i++)
            if (left[i] != right[i]) return false;
        return true;
    }

    std::size_t hash_value() const
    {
        if (hash_valid) return cached_hash;
        std::size_t hash = sizeof(std::size_t) == 8
            ? (std::size_t)1469598103934665603ULL : (std::size_t)2166136261U;
        const std::size_t prime = sizeof(std::size_t) == 8
            ? (std::size_t)1099511628211ULL : (std::size_t)16777619U;
        const unsigned long long *words = data();
        for (std::size_t i = 0; i < word_count; i++)
        {
            hash ^= (std::size_t)words[i];
            hash *= prime;
            if (sizeof(std::size_t) == 4)
            {
                hash ^= (std::size_t)(words[i] >> 32);
                hash *= prime;
            }
        }
        cached_hash = hash;
        hash_valid = true;
        return hash;
    }
};

struct TMSupportHash
{
    std::size_t operator()(const TMSupportKey &support) const
    {
        return support.hash_value();
    }
};

struct TMSearchTransition
{
    TMSupportKey next_support;
    TMSearchMoments next_moments;
    double t[3];
    double u[3][3];
    double score;
    double GDT_list[5];
    double maxsub;
    std::size_t last_seed;
};

inline void copy_TMSearchPose(const TMSearchTransition &transition, double t[3],
    double u[3][3])
{
    for (int i = 0; i < 3; i++)
    {
        t[i] = transition.t[i];
        for (int j = 0; j < 3; j++) u[i][j] = transition.u[i][j];
    }
}

inline void save_TMSearchPose(TMSearchTransition &transition, const double t[3],
    const double u[3][3])
{
    for (int i = 0; i < 3; i++)
    {
        transition.t[i] = t[i];
        for (int j = 0; j < 3; j++) transition.u[i][j] = u[i][j];
    }
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
