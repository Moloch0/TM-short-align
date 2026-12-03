#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {
namespace {

Pose compose_pca_pose(
    const Scalar* query_centroid,
    const Scalar* target_centroid,
    const Scalar* query_axes,
    const Scalar* target_axes
) {
    Pose pose;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            double value = 0.0;
            for (int inner = 0; inner < 3; ++inner) {
                value += static_cast<double>(query_axes[row * 3 + inner])
                    * target_axes[column * 3 + inner];
            }
            pose.rotation[row * 3 + column] = value;
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        pose.translation[axis] = target_centroid[axis]
            - query_centroid[0] * pose.rotation[axis]
            - query_centroid[1] * pose.rotation[3 + axis]
            - query_centroid[2] * pose.rotation[6 + axis];
    }
    return pose;
}

}  // namespace

void generate_spectral_seeds(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    const Scalar* query_centroids,
    const Scalar* target_centroids,
    const Scalar* query_axes,
    const Scalar* target_axes,
    const Scalar* query_descriptors,
    const Scalar* target_descriptors,
    const Scalar* query_weights,
    const Scalar* target_weights,
    const std::int16_t* query_starts,
    const std::int16_t* target_starts,
    const std::int16_t* query_lengths,
    const std::int16_t* target_lengths,
    int query_token_count,
    int target_token_count,
    int min_matches,
    const std::string& support_pair_mode,
    PoseInitMode pose_init,
    int seed_budget,
    bool use_band,
    std::vector<AlignmentSeed>& seeds
) {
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
    seeds.clear();
    const int query_deletion_budget = query_length - min_matches;
    const int target_deletion_budget = target_length - min_matches;
    for (int query_token = 0; query_token < query_token_count; ++query_token) {
        for (int target_token = 0;
             target_token < target_token_count;
             ++target_token) {
            const bool equal_length =
                query_lengths[query_token] == target_lengths[target_token];
            if (
                (support_pair_mode == "equal_length" && !equal_length)
                || (support_pair_mode == "cross_length" && equal_length)
            ) {
                continue;
            }
            if (use_band) {
                const int window = query_lengths[query_token];
                const int start_difference = query_starts[query_token]
                    - target_starts[target_token];
                const int minimum_difference = start_difference
                    - window + 1;
                const int maximum_difference = start_difference
                    + window - 1;
                if (
                    minimum_difference > query_deletion_budget
                    || maximum_difference < -target_deletion_budget
                ) {
                    continue;
                }
            }

            AlignmentSeed seed;
            seed.has_pose = true;
            if (
                query_lengths[query_token] == 2
                || target_lengths[target_token] == 2
            ) {
                seed.pose = fit_endpoint_pose(
                    query,
                    target,
                    query_starts[query_token],
                    query_lengths[query_token],
                    target_starts[target_token],
                    target_lengths[target_token]
                );
            } else if (pose_init != PoseInitMode::Kabsch) {
                seed.pose = compose_pca_pose(
                    query_centroids + query_token * 3,
                    target_centroids + target_token * 3,
                    query_axes + query_token * 9,
                    target_axes + target_token * 9
                );
            } else {
                if (!equal_length) {
                    throw std::invalid_argument(
                        "Kabsch seed pose requires equal-length intervals"
                    );
                }
                seed.pose = fit_fragment_pose(
                    query,
                    target,
                    query_starts[query_token],
                    target_starts[target_token],
                    query_lengths[query_token]
                );
            }
            if (seed_budget > 0) {
                double descriptor_score = 0.0;
                for (int component = 0; component < 3; ++component) {
                    const double difference =
                        query_descriptors[query_token * 3 + component]
                        - target_descriptors[target_token * 3 + component];
                    descriptor_score += difference * difference;
                }
                seed.rank_score = descriptor_score;
            }
            seeds.push_back(std::move(seed));
        }
    }

    if (seed_budget > 0) {
        const auto seed_better = [](
            const AlignmentSeed& first,
            const AlignmentSeed& second
        ) {
            return first.rank_score < second.rank_score;
        };
        // A positive budget explicitly enables descriptor ranking.  With the
        // production budget of zero, preserve every allowed support pair in
        // deterministic generation order, matching pose_ranking=none in the
        // RMSD aligner.
        std::stable_sort(
            seeds.begin(),
            seeds.end(),
            seed_better
        );
        if (seeds.size() > static_cast<std::size_t>(seed_budget)) {
            seeds.resize(static_cast<std::size_t>(seed_budget));
        }
    }
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
