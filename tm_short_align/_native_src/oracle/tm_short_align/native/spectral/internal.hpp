#pragma once

#include "types.hpp"

namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral {

int available_threads();
int resolve_threads(int requested, py::ssize_t work_items);
void validate_finite(const CoordinateArray& values, const char* name);

void symmetric_eigensystem_3x3(
    const std::array<double, 9>& input,
    std::array<double, 3>& eigenvalues,
    std::array<double, 9>& eigenvectors
);

py::dict build_regular_spectral_token_bank_scales_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> scales,
    double stride_fraction,
    int num_threads
);

}  // namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral
