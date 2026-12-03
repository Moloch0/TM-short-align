#pragma once

#include "../search/aligned_allocator.hpp"
#include "../search/rigid_fit.hpp"
#include <cstddef>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace batch_detail {

using namespace detail;

struct Batch4Workspace {
    std::size_t stride = 0;
    std::vector<double, TMAlignedAllocator<double, 64> > coordinates;
    std::vector<TMSearchMoments> prefix[4];

    double* stream(int index) { return coordinates.data() + index * stride; }

    void load(const float* a, const float* b, std::size_t pair_stride,
              int length) {
        const std::size_t values = static_cast<std::size_t>(length) * 4;
        stride = (values + 7) & ~std::size_t(7);
        coordinates.resize(13 * stride);
        double* x0 = stream(0); double* x1 = stream(1); double* x2 = stream(2);
        double* y0 = stream(3); double* y1 = stream(4); double* y2 = stream(5);
        double* xs0 = stream(6); double* xs1 = stream(7); double* xs2 = stream(8);
        double* ys0 = stream(9); double* ys1 = stream(10); double* ys2 = stream(11);
        for (int lane = 0; lane < 4; ++lane) {
            const float* pa = a + static_cast<std::size_t>(lane) * pair_stride;
            const float* pb = b + static_cast<std::size_t>(lane) * pair_stride;
            const double ox = pa[0], oy = pa[1], oz = pa[2];
            const double px = pb[0], py = pb[1], pz = pb[2];
            prefix[lane].resize(length + 1);
            clear_TMSearchMoments(prefix[lane][0]);
            for (int residue = 0; residue < length; ++residue) {
                const std::size_t src = static_cast<std::size_t>(residue) * 3;
                const std::size_t dst = static_cast<std::size_t>(residue) * 4 + lane;
                const double ax = pa[src], ay = pa[src + 1], az = pa[src + 2];
                const double bx = pb[src], by = pb[src + 1], bz = pb[src + 2];
                x0[dst] = ax; x1[dst] = ay; x2[dst] = az;
                y0[dst] = bx; y1[dst] = by; y2[dst] = bz;
                xs0[dst] = ax - ox; xs1[dst] = ay - oy; xs2[dst] = az - oz;
                ys0[dst] = bx - px; ys1[dst] = by - py; ys2[dst] = bz - pz;
                prefix[lane][residue + 1] = prefix[lane][residue];
                double av[3] = {ax, ay, az};
                double bv[3] = {bx, by, bz};
                double oa[3] = {ox, oy, oz};
                double ob[3] = {px, py, pz};
                add_TMSearchMoment(prefix[lane][residue + 1], av, bv, oa, ob);
            }
        }
    }
};

}  // namespace batch_detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
