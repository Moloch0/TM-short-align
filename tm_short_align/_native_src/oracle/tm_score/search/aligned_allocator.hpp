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

#include <cstddef>
#include <cstdlib>
#include <new>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

template <typename T, std::size_t Alignment>
struct TMAlignedAllocator
{
    typedef T value_type;
    typedef T *pointer;
    typedef const T *const_pointer;
    typedef T &reference;
    typedef const T &const_reference;
    typedef std::size_t size_type;
    typedef std::ptrdiff_t difference_type;

    template <typename U> struct rebind
    {
        typedef TMAlignedAllocator<U, Alignment> other;
    };

    TMAlignedAllocator() {}
    template <typename U>
    TMAlignedAllocator(const TMAlignedAllocator<U, Alignment> &) {}

    pointer allocate(size_type count, const void * = NULL)
    {
        if (count > size_type(-1) / sizeof(T)) throw std::bad_alloc();
        void *memory = NULL;
        if (::posix_memalign(&memory, Alignment, count * sizeof(T)) != 0)
            throw std::bad_alloc();
        return static_cast<pointer>(memory);
    }

    void deallocate(pointer memory, size_type)
    {
        std::free(memory);
    }
};

template <typename T, typename U, std::size_t Alignment>
bool operator==(const TMAlignedAllocator<T, Alignment> &,
    const TMAlignedAllocator<U, Alignment> &)
{
    return true;
}

template <typename T, typename U, std::size_t Alignment>
bool operator!=(const TMAlignedAllocator<T, Alignment> &,
    const TMAlignedAllocator<U, Alignment> &)
{
    return false;
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
