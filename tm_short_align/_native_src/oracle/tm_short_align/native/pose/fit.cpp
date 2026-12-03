#include "../internal.hpp"
#include "geometry.hpp"
#include "../../../tm_score/search/rigid_fit.hpp"
#include <array>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_short_align {
namespace native {

using pose_detail::tm_matrix_to_row_pose;
using namespace tm_score::detail;

namespace {

Pose fit_fragment_moments(const TMSearchMoments& moments,
    const double origin_x[3], const double origin_y[3]) {
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    KabschFromMoments(moments, origin_x, origin_y, translation, rotation);
    Pose pose;
    tm_matrix_to_row_pose(translation, rotation, pose);
    return pose;
}

}  // namespace

Pose fit_correspondence_pose(
    const Scalar* query,
    const Scalar* target,
    int query_length,
    int target_length,
    std::uint32_t query_mask,
    std::uint32_t target_mask,
    int matched_length
) {
    std::array<int, 32> query_indices{};
    std::array<int, 32> target_indices{};
    int query_count = 0;
    int target_count = 0;
    for (int index = 0; index < query_length; ++index) {
        if (query_mask & (std::uint32_t{1} << index)) {
            query_indices[query_count++] = index;
        }
    }
    for (int index = 0; index < target_length; ++index) {
        if (target_mask & (std::uint32_t{1} << index)) {
            target_indices[target_count++] = index;
        }
    }
    if (query_count != matched_length || target_count != matched_length) {
        throw std::invalid_argument(
            "correspondence masks disagree with matched_length"
        );
    }
    if (matched_length < 2) {
        throw std::invalid_argument(
            "correspondence pose requires at least two matches"
        );
    }

    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    if (matched_length == 2) {
        double x_first[3];
        double x_second[3];
        double y_first[3];
        double y_second[3];
        for (int axis = 0; axis < 3; ++axis) {
            x_first[axis] = query[query_indices[0] * 3 + axis];
            x_second[axis] = query[query_indices[1] * 3 + axis];
            y_first[axis] = target[target_indices[0] * 3 + axis];
            y_second[axis] = target[target_indices[1] * 3 + axis];
        }
        TwoPointMidpointPose(
            x_first,
            x_second,
            y_first,
            y_second,
            translation,
            rotation
        );
    } else {
        double origin_x[3];
        double origin_y[3];
        for (int axis = 0; axis < 3; ++axis) {
            origin_x[axis] = query[query_indices[0] * 3 + axis];
            origin_y[axis] = target[target_indices[0] * 3 + axis];
        }
        TMSearchMoments moments;
        clear_TMSearchMoments(moments);
        for (int rank = 0; rank < matched_length; ++rank) {
            double x[3];
            double y[3];
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = query[query_indices[rank] * 3 + axis];
                y[axis] = target[target_indices[rank] * 3 + axis];
            }
            add_TMSearchMoment(moments, x, y, origin_x, origin_y);
        }
        KabschFromMoments(moments, origin_x, origin_y, translation, rotation);
    }
    Pose pose;
    tm_matrix_to_row_pose(translation, rotation, pose);
    return pose;
}

Pose fit_fragment_pose(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int target_start,
    int length,
    TMSearchMoments* shorter_moments,
    int shortest
) {
    if (length < 2) {
        throw std::invalid_argument("fragment pose requires at least two points");
    }
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    if (length == 2) {
        double x_first[3];
        double x_second[3];
        double y_first[3];
        double y_second[3];
        for (int axis = 0; axis < 3; ++axis) {
            x_first[axis] = query[query_start * 3 + axis];
            x_second[axis] = query[(query_start + 1) * 3 + axis];
            y_first[axis] = target[target_start * 3 + axis];
            y_second[axis] = target[(target_start + 1) * 3 + axis];
        }
        TwoPointMidpointPose(
            x_first,
            x_second,
            y_first,
            y_second,
            translation,
            rotation
        );
    } else {
        double origin_x[3];
        double origin_y[3];
        for (int axis = 0; axis < 3; ++axis) {
            origin_x[axis] = query[query_start * 3 + axis];
            origin_y[axis] = target[target_start * 3 + axis];
        }
        TMSearchMoments moments;
        clear_TMSearchMoments(moments);
        for (int offset = 0; offset < length; ++offset) {
            double x[3];
            double y[3];
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = query[(query_start + offset) * 3 + axis];
                y[axis] = target[(target_start + offset) * 3 + axis];
            }
            add_TMSearchMoment(moments, x, y, origin_x, origin_y);
            if (shorter_moments != nullptr && moments.n >= shortest && moments.n < length) {
                shorter_moments[moments.n - shortest] = moments;
            }
        }
        return fit_fragment_moments(moments, origin_x, origin_y);
    }
    Pose pose;
    tm_matrix_to_row_pose(translation, rotation, pose);
    return pose;
}

Pose fit_endpoint_pose(
    const Scalar* query,
    const Scalar* target,
    int query_start,
    int query_length,
    int target_start,
    int target_length
) {
    if (query_length < 2 || target_length < 2) {
        throw std::invalid_argument(
            "endpoint pose requires intervals of length at least two"
        );
    }
    double x_first[3];
    double x_second[3];
    double y_first[3];
    double y_second[3];
    for (int axis = 0; axis < 3; ++axis) {
        x_first[axis] = query[query_start * 3 + axis];
        x_second[axis] = query[
            (query_start + query_length - 1) * 3 + axis
        ];
        y_first[axis] = target[target_start * 3 + axis];
        y_second[axis] = target[
            (target_start + target_length - 1) * 3 + axis
        ];
    }
    double translation[3] = {0.0, 0.0, 0.0};
    double rotation[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    const bool valid = TwoPointMidpointPose(
        x_first,
        x_second,
        y_first,
        y_second,
        translation,
        rotation
    );
    if (!valid) {
        for (int axis = 0; axis < 3; ++axis) {
            translation[axis] = 0.5 * (y_first[axis] + y_second[axis])
                - 0.5 * (x_first[axis] + x_second[axis]);
        }
    }
    Pose pose;
    tm_matrix_to_row_pose(translation, rotation, pose);
    return pose;
}

}  // namespace native
}  // namespace tm_short_align
}  // namespace oracle
}  // namespace tm_short_align_pkg
