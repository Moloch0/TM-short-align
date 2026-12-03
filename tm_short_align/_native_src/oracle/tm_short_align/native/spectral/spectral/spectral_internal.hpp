#pragma once

#include "../internal.hpp"

namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral {

std::vector<Scalar> spectral_layout_weights(
    const std::vector<std::pair<int, int>>& layout
);
void build_spectral_tokens_one(
    const Scalar* coordinates,
    int length,
    const std::vector<std::pair<int, int>>& layout,
    const std::vector<Scalar>& layout_weights,
    SpectralTokenRecord* output
);

}  // namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral
