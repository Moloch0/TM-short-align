#include "spectral_internal.hpp"

namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral {

std::vector<Scalar> spectral_layout_weights(
    const std::vector<std::pair<int, int>>& layout
) {
    std::unordered_map<int, int> counts;
    for (const auto& interval : layout) {
        ++counts[interval.second];
    }
    const double inverse_scales = 1.0 / counts.size();
    std::vector<Scalar> weights;
    weights.reserve(layout.size());
    for (const auto& interval : layout) {
        weights.push_back(static_cast<Scalar>(
            inverse_scales / counts[interval.second]
        ));
    }
    return weights;
}

void build_spectral_tokens_one(
    const Scalar* coordinates,
    int length,
    const std::vector<std::pair<int, int>>& layout,
    const std::vector<Scalar>& layout_weights,
    SpectralTokenRecord* output
) {
    std::vector<std::array<double, 3>> prefix_sum(length + 1);
    std::vector<std::array<double, 3>> prefix_index_sum(length + 1);
    std::vector<std::array<double, 3>> prefix_index2_sum(length + 1);
    std::vector<std::array<double, 9>> prefix_second(length + 1);
    std::vector<std::array<double, 3>> curvature(length);
    std::vector<std::array<double, 3>> prefix_curvature(length + 1);
    for (int index = 0; index < length; ++index) {
        const Scalar* point = coordinates + index * 3;
        for (int axis = 0; axis < 3; ++axis) {
            prefix_sum[index + 1][axis] =
                prefix_sum[index][axis] + point[axis];
            prefix_index_sum[index + 1][axis] =
                prefix_index_sum[index][axis] + index * point[axis];
            prefix_index2_sum[index + 1][axis] =
                prefix_index2_sum[index][axis]
                + static_cast<double>(index) * index * point[axis];
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                prefix_second[index + 1][row * 3 + column] =
                    prefix_second[index][row * 3 + column]
                    + static_cast<double>(point[row]) * point[column];
            }
        }
    }
    for (int index = 1; index + 1 < length; ++index) {
        const Scalar* previous = coordinates + (index - 1) * 3;
        const Scalar* current = coordinates + index * 3;
        const Scalar* next = coordinates + (index + 1) * 3;
        const double ax = current[0] - previous[0];
        const double ay = current[1] - previous[1];
        const double az = current[2] - previous[2];
        const double bx = next[0] - current[0];
        const double by = next[1] - current[1];
        const double bz = next[2] - current[2];
        curvature[index] = {
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        };
    }
    for (int index = 0; index < length; ++index) {
        for (int axis = 0; axis < 3; ++axis) {
            prefix_curvature[index + 1][axis] =
                prefix_curvature[index][axis] + curvature[index][axis];
        }
    }

    for (std::size_t token_index = 0; token_index < layout.size(); ++token_index) {
        const int start = layout[token_index].first;
        const int window = layout[token_index].second;
        const int stop = start + window;
        std::array<double, 3> total{};
        std::array<double, 3> indexed_total{};
        std::array<double, 3> indexed2_total{};
        std::array<double, 3> centroid{};
        for (int axis = 0; axis < 3; ++axis) {
            total[axis] = prefix_sum[stop][axis] - prefix_sum[start][axis];
            indexed_total[axis] =
                prefix_index_sum[stop][axis] - prefix_index_sum[start][axis];
            indexed2_total[axis] =
                prefix_index2_sum[stop][axis] - prefix_index2_sum[start][axis];
            centroid[axis] = total[axis] / window;
        }
        std::array<double, 9> covariance{};
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                covariance[row * 3 + column] =
                    (prefix_second[stop][row * 3 + column]
                        - prefix_second[start][row * 3 + column]) / window
                    - centroid[row] * centroid[column];
            }
        }
        for (int row = 0; row < 3; ++row) {
            for (int column = row + 1; column < 3; ++column) {
                const double value = 0.5 * (
                    covariance[row * 3 + column]
                    + covariance[column * 3 + row]
                );
                covariance[row * 3 + column] = value;
                covariance[column * 3 + row] = value;
            }
        }
        std::array<double, 3> eigenvalues{};
        std::array<double, 9> axes{};
        symmetric_eigensystem_3x3(covariance, eigenvalues, axes);

        const double center_index = 0.5 * (start + stop - 1);
        const double mean_q2 = (window * window - 1.0) / 12.0;
        std::array<double, 3> direction{};
        std::array<double, 3> bend{};
        std::array<double, 3> normal{};
        for (int axis = 0; axis < 3; ++axis) {
            direction[axis] = indexed_total[axis] - center_index * total[axis];
            bend[axis] = indexed2_total[axis]
                - 2.0 * center_index * indexed_total[axis]
                + (center_index * center_index - mean_q2) * total[axis];
            normal[axis] = prefix_curvature[stop - 1][axis]
                - prefix_curvature[start + 1][axis];
        }
        auto projection = [&axes](const std::array<double, 3>& value, int column) {
            return value[0] * axes[column]
                + value[1] * axes[3 + column]
                + value[2] * axes[6 + column];
        };
        const double direction_projection = projection(direction, 0);
        const double first_sign = direction_projection >= 0.0 ? 1.0 : -1.0;
        const double bend_projection = projection(bend, 1);
        const double normal_projection = projection(normal, 2);
        double bend_norm = 0.0;
        double normal_norm = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            bend_norm += bend[axis] * bend[axis];
            normal_norm += normal[axis] * normal[axis];
        }
        const double bend_confidence = std::abs(bend_projection)
            / std::max(std::sqrt(bend_norm), 1.0e-24);
        const double normal_confidence = std::abs(normal_projection)
            / std::max(std::sqrt(normal_norm), 1.0e-24);
        double second_sign = 1.0;
        if (bend_confidence >= normal_confidence) {
            second_sign = bend_projection >= 0.0 ? 1.0 : -1.0;
        } else {
            const double third_sign = normal_projection >= 0.0 ? 1.0 : -1.0;
            second_sign = first_sign * third_sign;
        }
        for (int row = 0; row < 3; ++row) {
            axes[row * 3] *= first_sign;
            axes[row * 3 + 1] *= second_sign;
        }
        axes[2] = axes[3] * axes[7] - axes[6] * axes[4];
        axes[5] = axes[6] * axes[1] - axes[0] * axes[7];
        axes[8] = axes[0] * axes[4] - axes[3] * axes[1];

        SpectralTokenRecord& token = output[token_index];
        for (int axis = 0; axis < 3; ++axis) {
            token.centroid[axis] = static_cast<Scalar>(centroid[axis]);
        }
        for (int index = 0; index < 9; ++index) {
            token.axes[index] = static_cast<Scalar>(axes[index]);
        }
        const double trace = std::max(
            eigenvalues[0] + eigenvalues[1] + eigenvalues[2],
            1.0e-24
        );
        token.descriptor[0] = static_cast<Scalar>(0.5 * std::log(trace));
        token.descriptor[1] = static_cast<Scalar>(
            (eigenvalues[0] * eigenvalues[0]
                + eigenvalues[1] * eigenvalues[1]
                + eigenvalues[2] * eigenvalues[2]) / (trace * trace)
        );
        token.descriptor[2] = static_cast<Scalar>(
            eigenvalues[0] * eigenvalues[1] * eigenvalues[2]
            / (trace * trace * trace)
        );
        token.weight = layout_weights[token_index];
        token.start = static_cast<std::int16_t>(start);
        token.length = static_cast<std::int16_t>(window);
    }
}


}  // namespace tm_short_align_pkg::oracle::tm_short_align::native::spectral
