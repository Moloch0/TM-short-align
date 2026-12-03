#include "spectral_internal.hpp"
#include "../common/token_bank_io.hpp"

namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral {

py::dict build_regular_spectral_token_bank_scales_native(
    const CoordinateArray& coordinates,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> scales,
    double stride_fraction,
    int num_threads
) {
    if (coordinates.ndim() != 3 || coordinates.shape(2) != 3) {
        throw std::invalid_argument(
            "coordinates must have shape (nodes, length, 3)"
        );
    }
    if (scales.ndim() != 1 || scales.shape(0) <= 0) {
        throw std::invalid_argument("scales must be a nonempty 1D array");
    }
    const int node_count = static_cast<int>(coordinates.shape(0));
    const int length = static_cast<int>(coordinates.shape(1));
    if (node_count <= 0 || length <= 0) {
        throw std::invalid_argument("coordinates must not be empty");
    }
    if (
        !(stride_fraction > 0.0)
        || !(stride_fraction <= 1.0)
        || !std::isfinite(stride_fraction)
    ) {
        throw std::invalid_argument("invalid spectral stride fraction");
    }
    validate_finite(coordinates, "coordinates");

    std::vector<int> unique_scales;
    unique_scales.reserve(static_cast<std::size_t>(scales.shape(0)));
    for (py::ssize_t index = 0; index < scales.shape(0); ++index) {
        const int scale = scales.data()[index];
        if (scale < 2 || scale > length) {
            throw std::invalid_argument("explicit spectral scale is invalid");
        }
        if (
            std::find(unique_scales.begin(), unique_scales.end(), scale)
            == unique_scales.end()
        ) {
            unique_scales.push_back(scale);
        }
    }
    std::vector<std::pair<int, int>> layout;
    for (const int scale : unique_scales) {
        if (scale == length) {
            layout.emplace_back(0, scale);
            continue;
        }
        const int stride = std::max(
            1,
            static_cast<int>(std::ceil(scale * stride_fraction))
        );
        const int final = length - scale;
        int last = -1;
        for (int start = 0; start <= final; start += stride) {
            layout.emplace_back(start, scale);
            last = start;
        }
        if (last != final) {
            layout.emplace_back(final, scale);
        }
    }
    const auto weights = spectral_layout_weights(layout);
    const int token_count = static_cast<int>(layout.size());
    SpectralTokenBankArrays arrays(node_count, token_count, false);
    for (int token = 0; token < token_count; ++token) {
        arrays.weight_data[token] = weights[token];
        arrays.start_data[token] = static_cast<std::int16_t>(
            layout[static_cast<std::size_t>(token)].first
        );
        arrays.length_data[token] = static_cast<std::int16_t>(
            layout[static_cast<std::size_t>(token)].second
        );
    }

    const Scalar* coordinate_data = coordinates.data();
    const int threads = resolve_threads(num_threads, node_count);
    const auto started = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (node_count > 1)
        for (int node = 0; node < node_count; ++node) {
            std::vector<SpectralTokenRecord> records(
                static_cast<std::size_t>(token_count)
            );
            build_spectral_tokens_one(
                coordinate_data
                    + static_cast<std::size_t>(node) * length * 3,
                length,
                layout,
                weights,
                records.data()
            );
            for (int token = 0; token < token_count; ++token) {
                arrays.write_geometry(
                    node,
                    token,
                    token_count,
                    records[static_cast<std::size_t>(token)]
                );
            }
        }
    }
    const double elapsed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started
    ).count();
    py::dict result = arrays.result(token_count, elapsed_seconds, threads);
    result["strategy"] = "regular_explicit_scales";
    result["stride_fraction"] = stride_fraction;
    result["scale_count"] = static_cast<int>(unique_scales.size());
    return result;
}


}  // namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral
