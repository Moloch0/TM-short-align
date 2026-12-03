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

#include "common/legacy_kabsch_3x3.hpp"
#include <algorithm>
#include <cmath>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {
namespace detail {

struct TMSearchMoments
{
    int n;
    double sx[3];
    double sy[3];
    double sxy[3][3];
};

inline void clear_TMSearchMoments(TMSearchMoments &moments)
{
    moments.n = 0;
    for (int i = 0; i < 3; i++)
    {
        moments.sx[i] = 0;
        moments.sy[i] = 0;
        for (int j = 0; j < 3; j++) moments.sxy[i][j] = 0;
    }
}

inline void add_TMSearchMoment(TMSearchMoments &moments, const double *x,
    const double *y, const double origin_x[3], const double origin_y[3])
{
    double xs[3], ys[3];
    for (int i = 0; i < 3; i++)
    {
        xs[i] = x[i] - origin_x[i];
        ys[i] = y[i] - origin_y[i];
        moments.sx[i] += xs[i];
        moments.sy[i] += ys[i];
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            moments.sxy[i][j] += xs[i] * ys[j];
    moments.n++;
}

inline TMSearchMoments subtract_TMSearchMoments(const TMSearchMoments &end,
    const TMSearchMoments &begin)
{
    TMSearchMoments result;
    result.n = end.n - begin.n;
    for (int i = 0; i < 3; i++)
    {
        result.sx[i] = end.sx[i] - begin.sx[i];
        result.sy[i] = end.sy[i] - begin.sy[i];
        for (int j = 0; j < 3; j++)
            result.sxy[i][j] = end.sxy[i][j] - begin.sxy[i][j];
    }
    return result;
}

inline bool KabschFromMoments(const TMSearchMoments &moments,
    const double origin_x[3], const double origin_y[3], double t[3],
    double u[3][3])
{
    if (moments.n < 1) return false;

    const double inv_n = 1.0 / moments.n;
    double covariance[3][3];
    for (int axis = 0; axis < 3; axis++)
    {
        for (int j = 0; j < 3; j++)
        {
            covariance[j][axis] = moments.sxy[axis][j] -
                moments.sx[axis] * moments.sy[j] * inv_n;
        }
    }
    const bool ok =
        tm_short_align_pkg::geometry::common::legacy_kabsch_rotation_from_covariance(
            covariance, u
        );
    double xc[3], yc[3];
    for (int i = 0; i < 3; i++)
    {
        xc[i] = origin_x[i] + moments.sx[i] * inv_n;
        yc[i] = origin_y[i] + moments.sy[i] * inv_n;
    }
    for (int i = 0; i < 3; i++)
        t[i] = ((yc[i] - u[i][0] * xc[0]) - u[i][1] * xc[1]) -
            u[i][2] * xc[2];
    return ok;
}

inline bool TwoPointMidpointPose(const double x_first[3], const double x_second[3],
    const double y_first[3], const double y_second[3], double t[3],
    double u[3][3])
{
    double x_direction[3], y_direction[3];
    double x_norm2 = 0.0, y_norm2 = 0.0;
    for (int axis = 0; axis < 3; axis++)
    {
        x_direction[axis] = x_second[axis] - x_first[axis];
        y_direction[axis] = y_second[axis] - y_first[axis];
        x_norm2 += x_direction[axis] * x_direction[axis];
        y_norm2 += y_direction[axis] * y_direction[axis];
    }
    if (x_norm2 <= 1.0e-24 || y_norm2 <= 1.0e-24) return false;

    const double inverse_x_norm = 1.0 / sqrt(x_norm2);
    const double inverse_y_norm = 1.0 / sqrt(y_norm2);
    double a[3], b[3];
    double cosine = 0.0;
    for (int axis = 0; axis < 3; axis++)
    {
        a[axis] = x_direction[axis] * inverse_x_norm;
        b[axis] = y_direction[axis] * inverse_y_norm;
        cosine += a[axis] * b[axis];
    }
    cosine = std::max(-1.0, std::min(1.0, cosine));

    if (cosine > -1.0 + 1.0e-12)
    {
        const double v[3] = {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        };
        const double k[3][3] = {
            {0.0, -v[2], v[1]},
            {v[2], 0.0, -v[0]},
            {-v[1], v[0], 0.0},
        };
        const double factor = 1.0 / (1.0 + cosine);
        for (int row = 0; row < 3; row++)
        {
            for (int column = 0; column < 3; column++)
            {
                double k_squared = 0.0;
                for (int inner = 0; inner < 3; inner++)
                    k_squared += k[row][inner] * k[inner][column];
                u[row][column] = (row == column ? 1.0 : 0.0) +
                    k[row][column] + factor * k_squared;
            }
        }
    }
    else
    {
        int basis_axis = 0;
        if (fabs(a[1]) < fabs(a[basis_axis])) basis_axis = 1;
        if (fabs(a[2]) < fabs(a[basis_axis])) basis_axis = 2;
        double basis[3] = {0.0, 0.0, 0.0};
        basis[basis_axis] = 1.0;
        double rotation_axis[3] = {
            a[1] * basis[2] - a[2] * basis[1],
            a[2] * basis[0] - a[0] * basis[2],
            a[0] * basis[1] - a[1] * basis[0],
        };
        const double axis_norm = sqrt(
            rotation_axis[0] * rotation_axis[0] +
            rotation_axis[1] * rotation_axis[1] +
            rotation_axis[2] * rotation_axis[2]);
        for (int axis = 0; axis < 3; axis++) rotation_axis[axis] /= axis_norm;
        for (int row = 0; row < 3; row++)
            for (int column = 0; column < 3; column++)
                u[row][column] = 2.0 * rotation_axis[row] *
                    rotation_axis[column] - (row == column ? 1.0 : 0.0);
    }

    double midpoint_x[3], midpoint_y[3];
    for (int axis = 0; axis < 3; axis++)
    {
        midpoint_x[axis] = 0.5 * (x_first[axis] + x_second[axis]);
        midpoint_y[axis] = 0.5 * (y_first[axis] + y_second[axis]);
    }
    for (int row = 0; row < 3; row++)
        t[row] = midpoint_y[row] - u[row][0] * midpoint_x[0] -
            u[row][1] * midpoint_x[1] - u[row][2] * midpoint_x[2];
    return true;
}

}  // namespace detail
}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
