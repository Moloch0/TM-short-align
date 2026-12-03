#include "internal.hpp"
#include "../../tm_score/score_mode.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace {

struct BatchOutputs {
    py::array_t<ResultScalar> tm_short;
    py::array_t<ResultScalar> raw_tm;
    py::array_t<ResultScalar> rmsd;
    py::array_t<std::uint32_t> query_mask;
    py::array_t<std::uint32_t> target_mask;
    py::array_t<std::uint8_t> matched_length;
    py::array_t<ResultScalar> rotation;
    py::array_t<ResultScalar> translation;
    py::array_t<ResultScalar> distances;
    py::array_t<std::uint8_t> status;

    ResultScalar* tm_short_data;
    ResultScalar* raw_tm_data;
    ResultScalar* rmsd_data;
    std::uint32_t* query_mask_data;
    std::uint32_t* target_mask_data;
    std::uint8_t* matched_length_data;
    ResultScalar* rotation_data;
    ResultScalar* translation_data;
    ResultScalar* distance_data;
    int distance_columns;
    std::uint8_t* status_data;

    explicit BatchOutputs(int batch, int maximum_matches)
        : tm_short(batch),
          raw_tm(batch),
          rmsd(batch),
          query_mask(batch),
          target_mask(batch),
          matched_length(batch),
          rotation({
              static_cast<py::ssize_t>(batch), py::ssize_t{3}, py::ssize_t{3}
          }),
          translation({static_cast<py::ssize_t>(batch), py::ssize_t{3}}),
          distances({
              static_cast<py::ssize_t>(batch),
              static_cast<py::ssize_t>(maximum_matches)
          }),
          status(batch),
          tm_short_data(tm_short.mutable_data()),
          raw_tm_data(raw_tm.mutable_data()),
          rmsd_data(rmsd.mutable_data()),
          query_mask_data(query_mask.mutable_data()),
          target_mask_data(target_mask.mutable_data()),
          matched_length_data(matched_length.mutable_data()),
          rotation_data(rotation.mutable_data()),
          translation_data(translation.mutable_data()),
          distance_data(distances.mutable_data()),
          distance_columns(maximum_matches),
          status_data(status.mutable_data()) {}

    void write(
        int pair,
        const AlignmentOutput& output,
        const Scalar* query,
        const Scalar* target,
        int query_length,
        int target_length
    ) {
        tm_short_data[pair] = output.tm_short;
        raw_tm_data[pair] = output.raw_tm;
        rmsd_data[pair] = output.rmsd;
        query_mask_data[pair] = output.query_mask;
        target_mask_data[pair] = output.target_mask;
        matched_length_data[pair] = static_cast<std::uint8_t>(
            output.matched_length
        );
        std::copy(
            output.pose.rotation.begin(),
            output.pose.rotation.end(),
            rotation_data + static_cast<std::size_t>(pair) * 9
        );
        std::copy(
            output.pose.translation.begin(),
            output.pose.translation.end(),
            translation_data + static_cast<std::size_t>(pair) * 3
        );
        ResultScalar* pair_distances = distance_data
            + static_cast<std::size_t>(pair) * distance_columns;
        std::fill_n(
            pair_distances,
            distance_columns,
            std::numeric_limits<ResultScalar>::quiet_NaN()
        );
        int query_index = 0;
        int target_index = 0;
        int rank = 0;
        while (rank < output.matched_length) {
            while (
                query_index < query_length
                && (output.query_mask & (std::uint32_t{1} << query_index)) == 0U
            ) {
                ++query_index;
            }
            while (
                target_index < target_length
                && (output.target_mask & (std::uint32_t{1} << target_index)) == 0U
            ) {
                ++target_index;
            }
            if (query_index >= query_length || target_index >= target_length) {
                throw std::runtime_error(
                    "alignment masks disagree with matched length"
                );
            }
            const Scalar* x = query + static_cast<std::size_t>(query_index) * 3;
            const Scalar* y = target + static_cast<std::size_t>(target_index) * 3;
            double distance2 = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                const double aligned =
                    x[0] * output.pose.rotation[axis]
                    + x[1] * output.pose.rotation[3 + axis]
                    + x[2] * output.pose.rotation[6 + axis]
                    + output.pose.translation[axis];
                const double residual = aligned - y[axis];
                distance2 += residual * residual;
            }
            pair_distances[rank] = std::sqrt(distance2);
            ++query_index;
            ++target_index;
            ++rank;
        }
        status_data[pair] = 0;
    }

    void write_error(int pair) {
        const ResultScalar nan =
            std::numeric_limits<ResultScalar>::quiet_NaN();
        tm_short_data[pair] = nan;
        raw_tm_data[pair] = nan;
        rmsd_data[pair] = nan;
        query_mask_data[pair] = 0;
        target_mask_data[pair] = 0;
        matched_length_data[pair] = 0;
        std::fill_n(rotation_data + static_cast<std::size_t>(pair) * 9, 9, nan);
        std::fill_n(translation_data + static_cast<std::size_t>(pair) * 3, 3, nan);
        std::fill_n(
            distance_data + static_cast<std::size_t>(pair) * distance_columns,
            distance_columns,
            nan
        );
        status_data[pair] = 1;
    }

    py::dict result() {
        py::dict output;
        output["tm_short"] = std::move(tm_short);
        output["raw_tm"] = std::move(raw_tm);
        output["rmsd"] = std::move(rmsd);
        output["query_mask"] = std::move(query_mask);
        output["target_mask"] = std::move(target_mask);
        output["matched_length"] = std::move(matched_length);
        output["rotation"] = std::move(rotation);
        output["translation"] = std::move(translation);
        output["distances"] = std::move(distances);
        output["status"] = std::move(status);
        return output;
    }
};

struct BatchShape {
    int batch = 0;
    int query_length = 0;
    int target_length = 0;
};

BatchShape validate_coordinates(
    const CoordinateArray& query,
    const CoordinateArray& target
) {
    if (
        query.ndim() != 3
        || target.ndim() != 3
        || query.shape(2) != 3
        || target.shape(2) != 3
        || query.shape(0) != target.shape(0)
    ) {
        throw std::invalid_argument(
            "query_coordinates and target_coordinates must have shapes "
            "(batch, query_length, 3) and (batch, target_length, 3)"
        );
    }
    BatchShape shape;
    shape.batch = static_cast<int>(query.shape(0));
    shape.query_length = static_cast<int>(query.shape(1));
    shape.target_length = static_cast<int>(target.shape(1));
    if (
        shape.batch <= 0
        || shape.query_length <= 0
        || shape.target_length <= 0
        || shape.query_length > 32
        || shape.target_length > 32
    ) {
        throw std::invalid_argument("TM-short alignment supports lengths 1..32");
    }
    const std::size_t query_values = static_cast<std::size_t>(shape.batch)
        * shape.query_length * 3;
    const std::size_t target_values = static_cast<std::size_t>(shape.batch)
        * shape.target_length * 3;
    for (std::size_t index = 0; index < query_values; ++index) {
        if (!std::isfinite(query.data()[index])) {
            throw std::invalid_argument("query_coordinates contain non-finite values");
        }
    }
    for (std::size_t index = 0; index < target_values; ++index) {
        if (!std::isfinite(target.data()[index])) {
            throw std::invalid_argument("target_coordinates contain non-finite values");
        }
    }
    return shape;
}

void validate_common_config(
    const BatchShape& shape,
    double alignment_d0,
    int min_matches,
    int max_matches,
    double gap_open,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations
) {
    if (
        !(alignment_d0 > 0.0)
        || !std::isfinite(alignment_d0)
        || min_matches < tm_score::kShortMinLength
        || max_matches < min_matches
        || max_matches > std::min(shape.query_length, shape.target_length)
        || max_matches > tm_score::kShortMaxLength
        || !std::isfinite(gap_open)
        || gap_open > 0.0
        || !(initial_support_cutoff > 0.0)
        || !std::isfinite(initial_support_cutoff)
        || !(refinement_support_cutoff > 0.0)
        || !std::isfinite(refinement_support_cutoff)
        || refinement_iterations < 0
    ) {
        throw std::invalid_argument("invalid TM-short alignment configuration");
    }
}

MinimumWindowPolicy parse_minimum_window(const std::string& value) {
    if (value == "2") return MinimumWindowPolicy::AlwaysTwo;
    if (value == "3") return MinimumWindowPolicy::AlwaysThree;
    if (value == "2-half") return MinimumWindowPolicy::TwoHalf;
    throw std::invalid_argument(
        "minimum_window must be '2', '3', or '2-half'"
    );
}

PoseInitMode parse_pose_init(const std::string& value) {
    if (value == "pca") return PoseInitMode::Pca;
    if (value == "kabsch") return PoseInitMode::Kabsch;
    throw std::invalid_argument("pose_init must be 'pca' or 'kabsch'");
}

ScaleOrder parse_scale_order(const std::string& value) {
    if (value == "coarse_to_fine") return ScaleOrder::CoarseToFine;
    if (value == "fine_to_coarse") return ScaleOrder::FineToCoarse;
    throw std::invalid_argument(
        "scale_order must be 'coarse_to_fine' or 'fine_to_coarse'"
    );
}

CorrespondencePoseSolver parse_correspondence_pose_solver(
    const std::string& value
) {
    if (value == "full_refine") {
        return CorrespondencePoseSolver::FullRefine;
    }
    if (value == "fragment_search") {
        return CorrespondencePoseSolver::FragmentSearch;
    }
    throw std::invalid_argument(
        "correspondence_pose_solver must be 'full_refine' or "
        "'fragment_search'"
    );
}

AlignmentMode parse_alignment_mode(const std::string& value) {
    if (value == "ordered") return AlignmentMode::Ordered;
    if (value == "gapless") return AlignmentMode::Gapless;
    throw std::invalid_argument(
        "alignment_mode must be 'ordered' or 'gapless'"
    );
}

void validate_finite_array(const CoordinateArray& array, const char* name) {
    const std::size_t count = static_cast<std::size_t>(array.size());
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(array.data()[index])) {
            throw std::invalid_argument(std::string(name) + " contains non-finite values");
        }
    }
}

void validate_token_metadata(
    const CoordinateArray& weights,
    const py::array_t<
        std::int16_t,
        py::array::c_style | py::array::forcecast>& starts,
    const py::array_t<
        std::int16_t,
        py::array::c_style | py::array::forcecast>& lengths,
    int batch,
    int tokens,
    int chain_length,
    const char* name
) {
    const std::size_t count = static_cast<std::size_t>(batch) * tokens;
    for (std::size_t index = 0; index < count; ++index) {
        const int start = starts.data()[index];
        const int length = lengths.data()[index];
        if (
            !(weights.data()[index] > 0.0F)
            || !std::isfinite(weights.data()[index])
            || start < 0
            || length < 2
            || start + length > chain_length
        ) {
            throw std::invalid_argument(std::string("invalid ") + name
                + " spectral token metadata");
        }
    }
}

}  // namespace

int available_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int resolve_threads(int requested, py::ssize_t work_items) {
    if (requested < 0) {
        throw std::invalid_argument("num_threads must be non-negative");
    }
    const int maximum = std::max(1, available_threads());
    const int desired = requested == 0
        ? std::min(maximum, 8)
        : std::min(requested, maximum);
    return std::max(1, std::min<int>(desired, static_cast<int>(work_items)));
}

py::dict align_batch_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    double alignment_d0,
    int min_matches,
    int max_matches,
    const std::string& support_pair_mode,
    const std::string& pose_init,
    double gap_open,
    const std::string& minimum_window,
    const std::string& scale_order,
    const std::string& correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    int seed_budget,
    bool use_band,
    int num_threads,
    const std::string& alignment_mode
) {
    const BatchShape shape = validate_coordinates(
        query_coordinates,
        target_coordinates
    );
    const MinimumWindowPolicy minimum_window_policy =
        parse_minimum_window(minimum_window);
    const PoseInitMode pose_init_mode = parse_pose_init(pose_init);
    const ScaleOrder scale_order_value = parse_scale_order(scale_order);
    const CorrespondencePoseSolver solver_value =
        parse_correspondence_pose_solver(correspondence_pose_solver);
    const AlignmentMode alignment_mode_value =
        parse_alignment_mode(alignment_mode);
    validate_common_config(
        shape,
        alignment_d0,
        min_matches,
        max_matches,
        gap_open,
        initial_support_cutoff,
        refinement_support_cutoff,
        refinement_iterations
    );
    if (alignment_mode_value == AlignmentMode::Gapless && gap_open != 0.0) {
        throw std::invalid_argument(
            "gap_open must be zero when alignment_mode='gapless'"
        );
    }
    if (
        support_pair_mode != "equal_length"
        && support_pair_mode != "cross_length"
        && support_pair_mode != "all_lengths"
    ) {
        throw std::invalid_argument("invalid spectral support-pair mode");
    }
    if (use_band && support_pair_mode != "equal_length") {
        throw std::invalid_argument(
            "spectral support-pair band requires equal_length mode"
        );
    }
    if (
        pose_init_mode == PoseInitMode::Kabsch
        && support_pair_mode != "equal_length"
    ) {
        throw std::invalid_argument(
            "pose_init='kabsch' requires equal_length support pairs"
        );
    }
    if (
        query_token_centroids.ndim() != 3
        || target_token_centroids.ndim() != 3
        || query_token_centroids.shape(0) != shape.batch
        || target_token_centroids.shape(0) != shape.batch
        || query_token_centroids.shape(2) != 3
        || target_token_centroids.shape(2) != 3
    ) {
        throw std::invalid_argument("invalid spectral token centroids");
    }
    const int query_tokens = static_cast<int>(query_token_centroids.shape(1));
    const int target_tokens = static_cast<int>(target_token_centroids.shape(1));
    const auto valid_token_arrays = [shape](
        const CoordinateArray& axes,
        const CoordinateArray& descriptors,
        const CoordinateArray& weights,
        const auto& starts,
        const auto& lengths,
        int tokens
    ) {
        return axes.ndim() == 4
            && axes.shape(0) == shape.batch
            && axes.shape(1) == tokens
            && axes.shape(2) == 3
            && axes.shape(3) == 3
            && descriptors.ndim() == 3
            && descriptors.shape(0) == shape.batch
            && descriptors.shape(1) == tokens
            && descriptors.shape(2) == 3
            && weights.ndim() == 2
            && weights.shape(0) == shape.batch
            && weights.shape(1) == tokens
            && starts.ndim() == 2
            && starts.shape(0) == shape.batch
            && starts.shape(1) == tokens
            && lengths.ndim() == 2
            && lengths.shape(0) == shape.batch
            && lengths.shape(1) == tokens;
    };
    if (
        !valid_token_arrays(
            query_token_axes,
            query_token_descriptors,
            query_token_weights,
            query_token_starts,
            query_token_lengths,
            query_tokens
        )
        || !valid_token_arrays(
            target_token_axes,
            target_token_descriptors,
            target_token_weights,
            target_token_starts,
            target_token_lengths,
            target_tokens
        )
        || query_tokens <= 0
        || target_tokens <= 0
        || seed_budget < 0
    ) {
        throw std::invalid_argument("inconsistent spectral token arrays");
    }
    validate_finite_array(query_token_centroids, "query_token_centroids");
    validate_finite_array(target_token_centroids, "target_token_centroids");
    validate_finite_array(query_token_axes, "query_token_axes");
    validate_finite_array(target_token_axes, "target_token_axes");
    validate_finite_array(query_token_descriptors, "query_token_descriptors");
    validate_finite_array(target_token_descriptors, "target_token_descriptors");
    validate_token_metadata(
        query_token_weights,
        query_token_starts,
        query_token_lengths,
        shape.batch,
        query_tokens,
        shape.query_length,
        "query"
    );
    validate_token_metadata(
        target_token_weights,
        target_token_starts,
        target_token_lengths,
        shape.batch,
        target_tokens,
        shape.target_length,
        "target"
    );

    BatchOutputs outputs(shape.batch, max_matches);
    const int threads = resolve_threads(num_threads, shape.batch);
    std::vector<PairWorkspace> workspaces(static_cast<std::size_t>(threads));
    const Scalar* query_data = query_coordinates.data();
    const Scalar* target_data = target_coordinates.data();
    const Scalar* query_centroid_data = query_token_centroids.data();
    const Scalar* target_centroid_data = target_token_centroids.data();
    const Scalar* query_axes_data = query_token_axes.data();
    const Scalar* target_axes_data = target_token_axes.data();
    const Scalar* query_descriptor_data = query_token_descriptors.data();
    const Scalar* target_descriptor_data = target_token_descriptors.data();
    const Scalar* query_weight_data = query_token_weights.data();
    const Scalar* target_weight_data = target_token_weights.data();
    const std::int16_t* query_start_data = query_token_starts.data();
    const std::int16_t* target_start_data = target_token_starts.data();
    const std::int16_t* query_length_data = query_token_lengths.data();
    const std::int16_t* target_length_data = target_token_lengths.data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (shape.batch > 1)
        for (int pair = 0; pair < shape.batch; ++pair) {
#ifdef _OPENMP
            PairWorkspace& workspace = workspaces[omp_get_thread_num()];
#else
            PairWorkspace& workspace = workspaces[0];
#endif
            try {
                const Scalar* query = query_data
                    + static_cast<std::size_t>(pair) * shape.query_length * 3;
                const Scalar* target = target_data
                    + static_cast<std::size_t>(pair) * shape.target_length * 3;
                generate_spectral_seeds(
                    query,
                    target,
                    shape.query_length,
                    shape.target_length,
                    query_centroid_data
                        + static_cast<std::size_t>(pair) * query_tokens * 3,
                    target_centroid_data
                        + static_cast<std::size_t>(pair) * target_tokens * 3,
                    query_axes_data
                        + static_cast<std::size_t>(pair) * query_tokens * 9,
                    target_axes_data
                        + static_cast<std::size_t>(pair) * target_tokens * 9,
                    query_descriptor_data
                        + static_cast<std::size_t>(pair) * query_tokens * 3,
                    target_descriptor_data
                        + static_cast<std::size_t>(pair) * target_tokens * 3,
                    query_weight_data
                        + static_cast<std::size_t>(pair) * query_tokens,
                    target_weight_data
                        + static_cast<std::size_t>(pair) * target_tokens,
                    query_start_data
                        + static_cast<std::size_t>(pair) * query_tokens,
                    target_start_data
                        + static_cast<std::size_t>(pair) * target_tokens,
                    query_length_data
                        + static_cast<std::size_t>(pair) * query_tokens,
                    target_length_data
                        + static_cast<std::size_t>(pair) * target_tokens,
                    query_tokens,
                    target_tokens,
                    min_matches,
                    support_pair_mode,
                    pose_init_mode,
                    seed_budget,
                    use_band,
                    workspace.seeds
                );
                AlignmentOutput result = align_from_seeds(
                    query,
                    target,
                    shape.query_length,
                    shape.target_length,
                    alignment_d0,
                    gap_open,
                    alignment_mode_value,
                    min_matches,
                    max_matches,
                    minimum_window_policy,
                    scale_order_value,
                    solver_value,
                    initial_support_cutoff,
                    refinement_support_cutoff,
                    refinement_iterations,
                    workspace
                );
                outputs.write(
                    pair,
                    result,
                    query,
                    target,
                    shape.query_length,
                    shape.target_length
                );
            } catch (...) {
                outputs.write_error(pair);
            }
        }
    }
    return outputs.result();
}

py::dict align_indexed_pairs_native(
    const CoordinateArray& query_coordinates,
    const CoordinateArray& target_coordinates,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>
        query_indices,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>
        target_indices,
    const CoordinateArray& query_token_centroids,
    const CoordinateArray& target_token_centroids,
    const CoordinateArray& query_token_axes,
    const CoordinateArray& target_token_axes,
    const CoordinateArray& query_token_descriptors,
    const CoordinateArray& target_token_descriptors,
    const CoordinateArray& query_token_weights,
    const CoordinateArray& target_token_weights,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_starts,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        query_token_lengths,
    py::array_t<std::int16_t, py::array::c_style | py::array::forcecast>
        target_token_lengths,
    double alignment_d0,
    int min_matches,
    int max_matches,
    const std::string& support_pair_mode,
    const std::string& pose_init,
    double gap_open,
    const std::string& minimum_window,
    const std::string& scale_order,
    const std::string& correspondence_pose_solver,
    double initial_support_cutoff,
    double refinement_support_cutoff,
    int refinement_iterations,
    int seed_budget,
    bool use_band,
    int num_threads,
    const std::string& alignment_mode
) {
    if (
        query_coordinates.ndim() != 3
        || target_coordinates.ndim() != 3
        || query_coordinates.shape(2) != 3
        || target_coordinates.shape(2) != 3
        || query_indices.ndim() != 1
        || target_indices.ndim() != 1
        || query_indices.shape(0) != target_indices.shape(0)
    ) {
        throw std::invalid_argument(
            "indexed coordinates must be 3D and pair indices must be equal 1D arrays"
        );
    }
    const int query_nodes = static_cast<int>(query_coordinates.shape(0));
    const int target_nodes = static_cast<int>(target_coordinates.shape(0));
    const int pair_count = static_cast<int>(query_indices.shape(0));
    const std::int64_t* query_index_data = query_indices.data();
    const std::int64_t* target_index_data = target_indices.data();
    BatchShape shape{
        pair_count,
        static_cast<int>(query_coordinates.shape(1)),
        static_cast<int>(target_coordinates.shape(1)),
    };
    if (
        query_nodes <= 0
        || target_nodes <= 0
        || pair_count <= 0
        || shape.query_length <= 0
        || shape.target_length <= 0
        || shape.query_length > 32
        || shape.target_length > 32
    ) {
        throw std::invalid_argument(
            "indexed TM-short alignment requires nonempty nodes and pairs with lengths 1..32"
        );
    }
    validate_finite_array(query_coordinates, "query_coordinates");
    validate_finite_array(target_coordinates, "target_coordinates");
    for (int pair = 0; pair < pair_count; ++pair) {
        const std::int64_t query_node = query_index_data[pair];
        const std::int64_t target_node = target_index_data[pair];
        if (
            query_node < 0
            || query_node >= query_nodes
            || target_node < 0
            || target_node >= target_nodes
        ) {
            throw std::invalid_argument("indexed pair contains an out-of-range node");
        }
    }

    const MinimumWindowPolicy minimum_window_policy =
        parse_minimum_window(minimum_window);
    const PoseInitMode pose_init_mode = parse_pose_init(pose_init);
    const ScaleOrder scale_order_value = parse_scale_order(scale_order);
    const CorrespondencePoseSolver solver_value =
        parse_correspondence_pose_solver(correspondence_pose_solver);
    const AlignmentMode alignment_mode_value =
        parse_alignment_mode(alignment_mode);
    validate_common_config(
        shape,
        alignment_d0,
        min_matches,
        max_matches,
        gap_open,
        initial_support_cutoff,
        refinement_support_cutoff,
        refinement_iterations
    );
    if (alignment_mode_value == AlignmentMode::Gapless && gap_open != 0.0) {
        throw std::invalid_argument(
            "gap_open must be zero when alignment_mode='gapless'"
        );
    }
    if (
        support_pair_mode != "equal_length"
        && support_pair_mode != "cross_length"
        && support_pair_mode != "all_lengths"
    ) {
        throw std::invalid_argument("invalid spectral support-pair mode");
    }
    if (use_band && support_pair_mode != "equal_length") {
        throw std::invalid_argument(
            "spectral support-pair band requires equal_length mode"
        );
    }
    if (
        pose_init_mode == PoseInitMode::Kabsch
        && support_pair_mode != "equal_length"
    ) {
        throw std::invalid_argument(
            "pose_init='kabsch' requires equal_length support pairs"
        );
    }
    if (
        query_token_centroids.ndim() != 3
        || target_token_centroids.ndim() != 3
        || query_token_centroids.shape(0) != query_nodes
        || target_token_centroids.shape(0) != target_nodes
        || query_token_centroids.shape(2) != 3
        || target_token_centroids.shape(2) != 3
    ) {
        throw std::invalid_argument("invalid indexed spectral token centroids");
    }
    const int query_tokens = static_cast<int>(query_token_centroids.shape(1));
    const int target_tokens = static_cast<int>(target_token_centroids.shape(1));
    const auto valid_metadata = [](const auto& values, int nodes, int tokens) {
        return (
            values.ndim() == 1 && values.shape(0) == tokens
        ) || (
            values.ndim() == 2
            && values.shape(0) == nodes
            && values.shape(1) == tokens
        );
    };
    const auto valid_token_arrays = [&valid_metadata](
        const CoordinateArray& axes,
        const CoordinateArray& descriptors,
        const CoordinateArray& weights,
        const auto& starts,
        const auto& lengths,
        int nodes,
        int tokens
    ) {
        return axes.ndim() == 4
            && axes.shape(0) == nodes
            && axes.shape(1) == tokens
            && axes.shape(2) == 3
            && axes.shape(3) == 3
            && descriptors.ndim() == 3
            && descriptors.shape(0) == nodes
            && descriptors.shape(1) == tokens
            && descriptors.shape(2) == 3
            && valid_metadata(weights, nodes, tokens)
            && valid_metadata(starts, nodes, tokens)
            && valid_metadata(lengths, nodes, tokens);
    };
    if (
        !valid_token_arrays(
            query_token_axes,
            query_token_descriptors,
            query_token_weights,
            query_token_starts,
            query_token_lengths,
            query_nodes,
            query_tokens
        )
        || !valid_token_arrays(
            target_token_axes,
            target_token_descriptors,
            target_token_weights,
            target_token_starts,
            target_token_lengths,
            target_nodes,
            target_tokens
        )
        || query_tokens <= 0
        || target_tokens <= 0
        || seed_budget < 0
    ) {
        throw std::invalid_argument("inconsistent indexed spectral token arrays");
    }
    validate_finite_array(query_token_centroids, "query_token_centroids");
    validate_finite_array(target_token_centroids, "target_token_centroids");
    validate_finite_array(query_token_axes, "query_token_axes");
    validate_finite_array(target_token_axes, "target_token_axes");
    validate_finite_array(query_token_descriptors, "query_token_descriptors");
    validate_finite_array(target_token_descriptors, "target_token_descriptors");
    const auto validate_indexed_metadata = [](
        const CoordinateArray& weights,
        const auto& starts,
        const auto& lengths,
        int nodes,
        int tokens,
        int chain_length,
        const char* name
    ) {
        const int rows = (
            weights.ndim() == 2
            || starts.ndim() == 2
            || lengths.ndim() == 2
        ) ? nodes : 1;
        for (int row = 0; row < rows; ++row) {
            const std::size_t offset = weights.ndim() == 1
                ? 0
                : static_cast<std::size_t>(row) * tokens;
            const std::size_t start_offset = starts.ndim() == 1
                ? 0
                : static_cast<std::size_t>(row) * tokens;
            const std::size_t length_offset = lengths.ndim() == 1
                ? 0
                : static_cast<std::size_t>(row) * tokens;
            for (int token = 0; token < tokens; ++token) {
                const Scalar weight = weights.data()[offset + token];
                const int start = starts.data()[start_offset + token];
                const int length = lengths.data()[length_offset + token];
                if (
                    !(weight > 0.0F)
                    || !std::isfinite(weight)
                    || start < 0
                    || length < 2
                    || start + length > chain_length
                ) {
                    throw std::invalid_argument(
                        std::string("invalid indexed ") + name
                        + " spectral token metadata"
                    );
                }
            }
        }
    };
    validate_indexed_metadata(
        query_token_weights,
        query_token_starts,
        query_token_lengths,
        query_nodes,
        query_tokens,
        shape.query_length,
        "query"
    );
    validate_indexed_metadata(
        target_token_weights,
        target_token_starts,
        target_token_lengths,
        target_nodes,
        target_tokens,
        shape.target_length,
        "target"
    );

    BatchOutputs outputs(pair_count, max_matches);
    const int threads = resolve_threads(num_threads, pair_count);
    std::vector<PairWorkspace> workspaces(static_cast<std::size_t>(threads));
    const Scalar* query_data = query_coordinates.data();
    const Scalar* target_data = target_coordinates.data();
    const Scalar* query_centroid_data = query_token_centroids.data();
    const Scalar* target_centroid_data = target_token_centroids.data();
    const Scalar* query_axes_data = query_token_axes.data();
    const Scalar* target_axes_data = target_token_axes.data();
    const Scalar* query_descriptor_data = query_token_descriptors.data();
    const Scalar* target_descriptor_data = target_token_descriptors.data();
    const Scalar* query_weight_data = query_token_weights.data();
    const Scalar* target_weight_data = target_token_weights.data();
    const std::int16_t* query_start_data = query_token_starts.data();
    const std::int16_t* target_start_data = target_token_starts.data();
    const std::int16_t* query_length_data = query_token_lengths.data();
    const std::int16_t* target_length_data = target_token_lengths.data();
    const bool query_shared_weights = query_token_weights.ndim() == 1;
    const bool target_shared_weights = target_token_weights.ndim() == 1;
    const bool query_shared_starts = query_token_starts.ndim() == 1;
    const bool target_shared_starts = target_token_starts.ndim() == 1;
    const bool query_shared_lengths = query_token_lengths.ndim() == 1;
    const bool target_shared_lengths = target_token_lengths.ndim() == 1;
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (pair_count > 1)
        for (int pair = 0; pair < pair_count; ++pair) {
#ifdef _OPENMP
            PairWorkspace& workspace = workspaces[omp_get_thread_num()];
#else
            PairWorkspace& workspace = workspaces[0];
#endif
            try {
                const int query_node = static_cast<int>(query_index_data[pair]);
                const int target_node = static_cast<int>(target_index_data[pair]);
                const Scalar* query = query_data
                    + static_cast<std::size_t>(query_node)
                        * shape.query_length * 3;
                const Scalar* target = target_data
                    + static_cast<std::size_t>(target_node)
                        * shape.target_length * 3;
                generate_spectral_seeds(
                    query,
                    target,
                    shape.query_length,
                    shape.target_length,
                    query_centroid_data
                        + static_cast<std::size_t>(query_node) * query_tokens * 3,
                    target_centroid_data
                        + static_cast<std::size_t>(target_node) * target_tokens * 3,
                    query_axes_data
                        + static_cast<std::size_t>(query_node) * query_tokens * 9,
                    target_axes_data
                        + static_cast<std::size_t>(target_node) * target_tokens * 9,
                    query_descriptor_data
                        + static_cast<std::size_t>(query_node) * query_tokens * 3,
                    target_descriptor_data
                        + static_cast<std::size_t>(target_node) * target_tokens * 3,
                    query_weight_data + (query_shared_weights
                        ? 0
                        : static_cast<std::size_t>(query_node) * query_tokens),
                    target_weight_data + (target_shared_weights
                        ? 0
                        : static_cast<std::size_t>(target_node) * target_tokens),
                    query_start_data + (query_shared_starts
                        ? 0
                        : static_cast<std::size_t>(query_node) * query_tokens),
                    target_start_data + (target_shared_starts
                        ? 0
                        : static_cast<std::size_t>(target_node) * target_tokens),
                    query_length_data + (query_shared_lengths
                        ? 0
                        : static_cast<std::size_t>(query_node) * query_tokens),
                    target_length_data + (target_shared_lengths
                        ? 0
                        : static_cast<std::size_t>(target_node) * target_tokens),
                    query_tokens,
                    target_tokens,
                    min_matches,
                    support_pair_mode,
                    pose_init_mode,
                    seed_budget,
                    use_band,
                    workspace.seeds
                );
                AlignmentOutput result = align_from_seeds(
                    query,
                    target,
                    shape.query_length,
                    shape.target_length,
                    alignment_d0,
                    gap_open,
                    alignment_mode_value,
                    min_matches,
                    max_matches,
                    minimum_window_policy,
                    scale_order_value,
                    solver_value,
                    initial_support_cutoff,
                    refinement_support_cutoff,
                    refinement_iterations,
                    workspace
                );
                outputs.write(
                    pair,
                    result,
                    query,
                    target,
                    shape.query_length,
                    shape.target_length
                );
            } catch (...) {
                outputs.write_error(pair);
            }
        }
    }
    return outputs.result();
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
