#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral {

using Scalar = float;
using CoordinateArray = py::array_t<
    Scalar,
    py::array::c_style | py::array::forcecast>;

struct SpectralTokenRecord {
    std::array<Scalar, 3> centroid{};
    std::array<Scalar, 9> axes{};
    std::array<Scalar, 3> descriptor{};
    Scalar weight = 0.0F;
    std::int16_t start = 0;
    std::int16_t length = 0;
};

}  // namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral
