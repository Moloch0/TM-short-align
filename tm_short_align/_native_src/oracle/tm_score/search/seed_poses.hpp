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

#include "../search_options.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

inline std::vector<int> make_TMScaleSchedule(int length, int minimum_fragment_length,
    TMScaleOrder scale_order, int maximum_scale_count = 0)
{
    const int minimum = std::min(minimum_fragment_length, length);
    std::vector<int> scales;

    if (scale_order == TMScaleOrder::CoarseToFine)
    {
        int width = length;
        while (width > minimum)
        {
            scales.push_back(width);
            width = std::max(minimum, width / 2);
        }
        if (scales.empty() || scales.back() != minimum)
            scales.push_back(minimum);
    }
    else
    {
        int width = minimum;
        scales.push_back(width);
        while (width < length)
        {
            width = width > length / 2 ? length : width * 2;
            scales.push_back(width);
        }
    }
    if (maximum_scale_count > 0
        && scales.size() > static_cast<std::size_t>(maximum_scale_count))
    {
        std::vector<int> limited;
        limited.reserve(maximum_scale_count);
        for (int index = 0; index < maximum_scale_count - 1; index++)
            limited.push_back(scales[index]);
        limited.push_back(scales.back());
        return limited;
    }
    return scales;
}

inline int TMScaleWindowStep(int width, int simplify_step,
    TMScaleStride scale_stride)
{
    if (scale_stride == TMScaleStride::Half) return (width + 1) / 2;
    if (scale_stride == TMScaleStride::Full) return width;
    return std::max(1, simplify_step);
}

inline bool TMSequencePcaFrame(double **points, int start, int length,
    double centroid[3], double axes[3][3])
{
    if (length < 3) return false;
    for (int axis = 0; axis < 3; axis++) centroid[axis] = 0.0;
    for (int index = 0; index < length; index++)
    {
        const double *point = points[start + index];
        for (int axis = 0; axis < 3; axis++) centroid[axis] += point[axis];
    }
    for (int axis = 0; axis < 3; axis++) centroid[axis] /= length;

    double covariance[3][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
    };
    for (int index = 0; index < length; index++)
    {
        double centered[3];
        for (int axis = 0; axis < 3; axis++)
            centered[axis] = points[start + index][axis] - centroid[axis];
        for (int row = 0; row < 3; row++)
            for (int column = 0; column < 3; column++)
                covariance[row][column] += centered[row] * centered[column];
    }
    for (int row = 0; row < 3; row++)
        for (int column = 0; column < 3; column++)
            covariance[row][column] /= length;

    double eigenvectors[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    for (int sweep = 0; sweep < 16; sweep++)
    {
        double largest = 0.0;
        for (int p = 0; p < 2; p++)
        {
            for (int q = p + 1; q < 3; q++)
            {
                const double apq = covariance[p][q];
                largest = std::max(largest, std::abs(apq));
                if (apq == 0.0) continue;
                const double app = covariance[p][p];
                const double aqq = covariance[q][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double tangent = std::copysign(
                    1.0 / (std::abs(tau) + std::hypot(1.0, tau)), tau);
                const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent);
                const double sine = tangent * cosine;
                for (int k = 0; k < 3; k++)
                {
                    if (k == p || k == q) continue;
                    const double akp = covariance[k][p];
                    const double akq = covariance[k][q];
                    covariance[k][p] = cosine * akp - sine * akq;
                    covariance[p][k] = covariance[k][p];
                    covariance[k][q] = sine * akp + cosine * akq;
                    covariance[q][k] = covariance[k][q];
                }
                covariance[p][p] = app - tangent * apq;
                covariance[q][q] = aqq + tangent * apq;
                covariance[p][q] = 0.0;
                covariance[q][p] = 0.0;
                for (int k = 0; k < 3; k++)
                {
                    const double vkp = eigenvectors[k][p];
                    const double vkq = eigenvectors[k][q];
                    eigenvectors[k][p] = cosine * vkp - sine * vkq;
                    eigenvectors[k][q] = sine * vkp + cosine * vkq;
                }
            }
        }
        const double scale = std::max(std::max(std::abs(covariance[0][0]),
            std::abs(covariance[1][1])),
            std::max(std::abs(covariance[2][2]), 1.0));
        if (largest <= 32.0 * std::numeric_limits<double>::epsilon() * scale)
            break;
    }

    std::array<int, 3> order = {{0, 1, 2}};
    std::sort(order.begin(), order.end(), [&covariance](int left, int right) {
        return covariance[left][left] > covariance[right][right];
    });
    double sorted_vectors[3][3];
    for (int column = 0; column < 3; column++)
        for (int row = 0; row < 3; row++)
            sorted_vectors[row][column] = eigenvectors[row][order[column]];

    double direction[3] = {0.0, 0.0, 0.0};
    double bend[3] = {0.0, 0.0, 0.0};
    double normal[3] = {0.0, 0.0, 0.0};
    const double center_index = 0.5 * (length - 1);
    const double mean_q2 = (length * length - 1.0) / 12.0;
    for (int index = 0; index < length; index++)
    {
        const double q = index - center_index;
        for (int axis = 0; axis < 3; axis++)
        {
            const double value = points[start + index][axis];
            direction[axis] += q * value;
            bend[axis] += (q * q - mean_q2) * value;
        }
    }
    for (int index = 1; index + 1 < length; index++)
    {
        const double *previous = points[start + index - 1];
        const double *current = points[start + index];
        const double *next = points[start + index + 1];
        const double ax = current[0] - previous[0];
        const double ay = current[1] - previous[1];
        const double az = current[2] - previous[2];
        const double bx = next[0] - current[0];
        const double by = next[1] - current[1];
        const double bz = next[2] - current[2];
        normal[0] += ay * bz - az * by;
        normal[1] += az * bx - ax * bz;
        normal[2] += ax * by - ay * bx;
    }
    const auto projection = [&sorted_vectors](const double value[3], int column) {
        return value[0] * sorted_vectors[0][column]
            + value[1] * sorted_vectors[1][column]
            + value[2] * sorted_vectors[2][column];
    };
    const double first_sign = projection(direction, 0) >= 0.0 ? 1.0 : -1.0;
    const double bend_projection = projection(bend, 1);
    const double normal_projection = projection(normal, 2);
    double bend_norm2 = 0.0;
    double normal_norm2 = 0.0;
    for (int axis = 0; axis < 3; axis++)
    {
        bend_norm2 += bend[axis] * bend[axis];
        normal_norm2 += normal[axis] * normal[axis];
    }
    const double bend_confidence = std::abs(bend_projection)
        / std::max(std::sqrt(bend_norm2), 1.0e-24);
    const double normal_confidence = std::abs(normal_projection)
        / std::max(std::sqrt(normal_norm2), 1.0e-24);
    double second_sign;
    if (bend_confidence >= normal_confidence)
        second_sign = bend_projection >= 0.0 ? 1.0 : -1.0;
    else
    {
        const double third_sign = normal_projection >= 0.0 ? 1.0 : -1.0;
        second_sign = first_sign * third_sign;
    }
    for (int row = 0; row < 3; row++)
    {
        axes[row][0] = sorted_vectors[row][0] * first_sign;
        axes[row][1] = sorted_vectors[row][1] * second_sign;
    }
    axes[0][2] = axes[1][0] * axes[2][1] - axes[2][0] * axes[1][1];
    axes[1][2] = axes[2][0] * axes[0][1] - axes[0][0] * axes[2][1];
    axes[2][2] = axes[0][0] * axes[1][1] - axes[1][0] * axes[0][1];
    return true;
}

inline bool TMSequencePcaPose(double **xtm, double **ytm, int start, int length,
    double t[3], double u[3][3])
{
    double x_centroid[3], y_centroid[3];
    double x_axes[3][3], y_axes[3][3];
    if (!TMSequencePcaFrame(xtm, start, length, x_centroid, x_axes)
        || !TMSequencePcaFrame(ytm, start, length, y_centroid, y_axes))
        return false;
    for (int row = 0; row < 3; row++)
    {
        for (int column = 0; column < 3; column++)
        {
            u[row][column] = 0.0;
            for (int axis = 0; axis < 3; axis++)
                u[row][column] += y_axes[row][axis] * x_axes[column][axis];
        }
        t[row] = y_centroid[row]
            - u[row][0] * x_centroid[0]
            - u[row][1] * x_centroid[1]
            - u[row][2] * x_centroid[2];
    }
    return true;
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
