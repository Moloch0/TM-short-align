#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernel.hpp"

namespace py = pybind11;

namespace {

using OracleScalar = float;
using ResultScalar = double;
constexpr int kDtypeContractVersion = 2;
static_assert(sizeof(OracleScalar) == 4, "OracleScalar must remain float32");

using OracleArray = py::array_t<
    OracleScalar,
    py::array::c_style | py::array::forcecast>;

int available_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

tm_short_align_pkg::oracle::tm_score::TMScoreMode parse_tm_score_mode(
    const std::string& value
) {
    using tm_short_align_pkg::oracle::tm_score::TMScoreMode;
    if (value == "classic") {
        return TMScoreMode::Classic;
    }
    if (value == "short") return TMScoreMode::Short;
    throw std::invalid_argument("mode must be classic or short");
}

tm_short_align_pkg::oracle::tm_score::TMScaleOrder parse_scale_order(
    const std::string& value
) {
    using tm_short_align_pkg::oracle::tm_score::TMScaleOrder;
    if (value == "coarse_to_fine") return TMScaleOrder::CoarseToFine;
    if (value == "fine_to_coarse") return TMScaleOrder::FineToCoarse;
    throw std::invalid_argument(
        "scale_order must be coarse_to_fine or fine_to_coarse"
    );
}

tm_short_align_pkg::oracle::tm_score::TMScaleStride parse_scale_stride(
    const std::string& value
) {
    using tm_short_align_pkg::oracle::tm_score::TMScaleStride;
    if (value == "1") return TMScaleStride::One;
    if (value == "half") return TMScaleStride::Half;
    if (value == "full") return TMScaleStride::Full;
    throw std::invalid_argument("scale_stride must be 1, half, or full");
}

void validate_pair_batches(const OracleArray& coords_a, const OracleArray& coords_b) {
    if (coords_a.ndim() != 3 || coords_a.shape(2) != 3) {
        throw std::invalid_argument("coords_a must have shape (batch, n, 3)");
    }
    if (coords_b.ndim() != 3 || coords_b.shape(2) != 3) {
        throw std::invalid_argument("coords_b must have shape (batch, n, 3)");
    }
    for (py::ssize_t axis = 0; axis < 3; ++axis) {
        if (coords_a.shape(axis) != coords_b.shape(axis)) {
            throw std::invalid_argument("coordinate batches must have identical shapes");
        }
    }
    const OracleScalar* values_a = coords_a.data();
    const OracleScalar* values_b = coords_b.data();
    for (py::ssize_t index = 0; index < coords_a.size(); ++index) {
        if (!std::isfinite(values_a[index]) || !std::isfinite(values_b[index])) {
            throw std::invalid_argument("coordinate batches must contain only finite values");
        }
    }
}

py::array_t<ResultScalar> compute_tm_scores_batch(
    const OracleArray& coords_a,
    const OracleArray& coords_b,
    const std::string& mode_name,
    int minimum_fragment_length,
    int num_threads,
    const std::string& scale_order_name,
    const std::string& scale_stride_name
) {
    validate_pair_batches(coords_a, coords_b);
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }

    const py::ssize_t batch_size = coords_a.shape(0);
    const py::ssize_t length = coords_a.shape(1);
    const auto mode = parse_tm_score_mode(mode_name);
    const auto scale_order = parse_scale_order(scale_order_name);
    const auto scale_stride = parse_scale_stride(scale_stride_name);
    py::array_t<ResultScalar> output(batch_size);

    {
        py::gil_scoped_release release;
        tm_short_align_pkg::oracle::tm_score::tm_score_batch_same_length(
            coords_a.data(),
            coords_b.data(),
            static_cast<std::size_t>(batch_size),
            static_cast<int>(length),
            mode,
            minimum_fragment_length,
            scale_order,
            scale_stride,
            output.mutable_data(),
            num_threads
        );
    }
    return output;
}

py::dict compute_tm_score_details_batch(
    const OracleArray& coords_a,
    const OracleArray& coords_b,
    const std::string& mode_name,
    int minimum_fragment_length,
    int num_threads,
    const std::string& scale_order_name,
    const std::string& scale_stride_name
) {
    validate_pair_batches(coords_a, coords_b);
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }

    const py::ssize_t batch_size = coords_a.shape(0);
    const py::ssize_t length = coords_a.shape(1);
    const auto mode = parse_tm_score_mode(mode_name);
    const auto scale_order = parse_scale_order(scale_order_name);
    const auto scale_stride = parse_scale_stride(scale_stride_name);
    py::array_t<ResultScalar> scores(batch_size);
    py::array_t<ResultScalar> raw_tm(batch_size);
    py::array_t<ResultScalar> third_point_backgrounds(batch_size);
    py::array_t<ResultScalar> rigid_backgrounds(batch_size);
    py::array_t<ResultScalar> d0_values(batch_size);
    py::array_t<ResultScalar> effective_counts(batch_size);
    py::array_t<ResultScalar> top3_sums(batch_size);
    py::array_t<ResultScalar> remainder_sums(batch_size);
    py::array_t<ResultScalar> participation_ratios(batch_size);
    py::array_t<ResultScalar> top3_fractions(batch_size);
    py::array_t<ResultScalar> distances({batch_size, length});
    py::array_t<ResultScalar> weights({batch_size, length});
    py::array_t<ResultScalar> rotations(
        {batch_size, static_cast<py::ssize_t>(3), static_cast<py::ssize_t>(3)});
    py::array_t<ResultScalar> translations(
        {batch_size, static_cast<py::ssize_t>(3)});
    py::array_t<std::int32_t> winning_seed_lengths(batch_size);
    py::array_t<std::int32_t> winning_seed_starts(batch_size);
    py::array_t<std::int32_t> winning_seed_ends(batch_size);
    py::array_t<std::int32_t> winning_refinement_iterations(batch_size);
    py::array_t<std::int32_t> winning_support_sizes(batch_size);
    py::array_t<std::int32_t> seed_counts(batch_size);
    py::array_t<std::int32_t> transition_evaluations(batch_size);
    py::array_t<std::int32_t> cross_seed_cache_hits(batch_size);
    py::array_t<std::int32_t> same_seed_cycle_hits(batch_size);

    tm_short_align_pkg::oracle::tm_score::TMScoreDetailBuffers output = {
        scores.mutable_data(),
        raw_tm.mutable_data(),
        third_point_backgrounds.mutable_data(),
        rigid_backgrounds.mutable_data(),
        d0_values.mutable_data(),
        effective_counts.mutable_data(),
        top3_sums.mutable_data(),
        remainder_sums.mutable_data(),
        participation_ratios.mutable_data(),
        top3_fractions.mutable_data(),
        distances.mutable_data(),
        weights.mutable_data(),
        rotations.mutable_data(),
        translations.mutable_data(),
        winning_seed_lengths.mutable_data(),
        winning_seed_starts.mutable_data(),
        winning_seed_ends.mutable_data(),
        winning_refinement_iterations.mutable_data(),
        winning_support_sizes.mutable_data(),
        seed_counts.mutable_data(),
        transition_evaluations.mutable_data(),
        cross_seed_cache_hits.mutable_data(),
        same_seed_cycle_hits.mutable_data(),
    };
    {
        py::gil_scoped_release release;
        tm_short_align_pkg::oracle::tm_score::tm_score_details_batch_same_length(
            coords_a.data(),
            coords_b.data(),
            static_cast<std::size_t>(batch_size),
            static_cast<int>(length),
            mode,
            minimum_fragment_length,
            scale_order,
            scale_stride,
            output,
            num_threads
        );
    }

    py::dict result;
    result["score"] = std::move(scores);
    if (mode == tm_short_align_pkg::oracle::tm_score::TMScoreMode::Short) {
        result["raw_tm"] = std::move(raw_tm);
        result["third_point_background"] = std::move(third_point_backgrounds);
        result["rigid_background"] = std::move(rigid_backgrounds);
        result["d0"] = std::move(d0_values);
    }
    result["effective_count"] = std::move(effective_counts);
    result["top3_sum"] = std::move(top3_sums);
    result["remainder_sum"] = std::move(remainder_sums);
    result["participation_ratio"] = std::move(participation_ratios);
    result["top3_fraction"] = std::move(top3_fractions);
    result["distances"] = std::move(distances);
    result["weights"] = std::move(weights);
    result["rotation"] = std::move(rotations);
    result["translation"] = std::move(translations);
    result["winning_seed_length"] = std::move(winning_seed_lengths);
    result["winning_seed_start"] = std::move(winning_seed_starts);
    result["winning_seed_end"] = std::move(winning_seed_ends);
    result["winning_refinement_iteration"] =
        std::move(winning_refinement_iterations);
    result["winning_support_size"] = std::move(winning_support_sizes);
    result["seed_count"] = std::move(seed_counts);
    result["transition_evaluations"] = std::move(transition_evaluations);
    result["cross_seed_cache_hits"] = std::move(cross_seed_cache_hits);
    result["same_seed_cycle_hits"] = std::move(same_seed_cycle_hits);
    return result;
}

using ResultArray = py::array_t<
    ResultScalar,
    py::array::c_style | py::array::forcecast>;

py::array_t<ResultScalar> map_short_scores(
    const ResultArray& raw_scores,
    int length
) {
    using namespace tm_short_align_pkg::oracle::tm_score;
    short_background_index(length);
    const py::buffer_info input = raw_scores.request();
    py::array_t<ResultScalar> output(input.shape);
    const ResultScalar* source = raw_scores.data();
    ResultScalar* target = output.mutable_data();
    for (py::ssize_t index = 0; index < raw_scores.size(); ++index) {
        target[index] = short_score(source[index], length);
    }
    return output;
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "Float32-coordinate, float64-result TM metric backend";
    module.def(
        "compute_tm_scores_batch",
        &compute_tm_scores_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("mode") = "classic",
        py::arg("minimum_fragment_length") = 2,
        py::arg("num_threads") = 0,
        py::arg("scale_order") = "coarse_to_fine",
        py::arg("scale_stride") = "1"
    );
    module.def(
        "compute_tm_score_details_batch",
        &compute_tm_score_details_batch,
        py::arg("coords_a"),
        py::arg("coords_b"),
        py::arg("mode") = "classic",
        py::arg("minimum_fragment_length") = 2,
        py::arg("num_threads") = 0,
        py::arg("scale_order") = "coarse_to_fine",
        py::arg("scale_stride") = "1"
    );
    module.def(
        "map_short_scores",
        &map_short_scores,
        py::arg("raw_scores"),
        py::arg("length")
    );
    module.def(
        "standard_scale",
        &tm_short_align_pkg::oracle::tm_score::standard_tm_scale,
        py::arg("length")
    );
    module.def(
        "short_third_background",
        &tm_short_align_pkg::oracle::tm_score::short_third_background,
        py::arg("length")
    );
    module.def(
        "short_rigid_background",
        &tm_short_align_pkg::oracle::tm_score::short_rigid_background,
        py::arg("length")
    );
    module.def(
        "short_score",
        &tm_short_align_pkg::oracle::tm_score::short_score,
        py::arg("raw_tm"),
        py::arg("length")
    );
    module.def("max_threads", &available_threads);
    module.attr("DTYPE_CONTRACT_VERSION") = kDtypeContractVersion;
    module.attr("COORD_DTYPE_NAME") = py::dtype::of<OracleScalar>().attr("name");
    module.attr("COORD_DTYPE_ITEMSIZE") = sizeof(OracleScalar);
    module.attr("RESULT_DTYPE_NAME") = py::dtype::of<ResultScalar>().attr("name");
    module.attr("RESULT_DTYPE_ITEMSIZE") = sizeof(ResultScalar);
    module.attr("SHORT_MIN_LENGTH") =
        tm_short_align_pkg::oracle::tm_score::kShortMinLength;
    module.attr("SHORT_MAX_LENGTH") =
        tm_short_align_pkg::oracle::tm_score::kShortMaxLength;
    module.attr("SHORT_SCORE_D0") =
        tm_short_align_pkg::oracle::tm_score::kShortScoreD0;
    module.attr("SHORT_SCORE_MINIMUM_FRAGMENT_LENGTH") =
        tm_short_align_pkg::oracle::tm_score::kShortMinimumFragmentLength;
    module.attr("SHORT_TWO_POINT_BACKGROUND") =
        tm_short_align_pkg::oracle::tm_score::kShortTwoPointBackground;
    module.attr("SHORT_SCORE_SCHEMA") =
        tm_short_align_pkg::oracle::tm_score::kShortScoreSchema;
    const auto& backgrounds =
        tm_short_align_pkg::oracle::tm_score::short_third_background_table();
    py::array_t<double> background_array(backgrounds.size());
    std::copy(
        backgrounds.begin(), backgrounds.end(), background_array.mutable_data());
    module.attr("SHORT_THIRD_BACKGROUND_ARRAY") =
        std::move(background_array);
#ifdef _OPENMP
    module.attr("OPENMP_ENABLED") = true;
#else
    module.attr("OPENMP_ENABLED") = false;
#endif
}
