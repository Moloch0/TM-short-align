#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {

enum class TMScoreMode {
    Classic,
    Short,
};

constexpr int kShortMinLength = 3;
constexpr int kShortMaxLength = 25;
constexpr double kShortScoreD0 = 0.5;
constexpr double kShortInitialSupportCutoff = 0.5;
constexpr double kShortRefinementSupportCutoff = 0.75;
constexpr int kShortMinimumFragmentLength = 2;
constexpr int kClassicMaximumScaleCount = 6;
constexpr double kShortTwoPointBackground = 1.9;
constexpr const char* kShortScoreSchema =
    "pepclust-tm-short-real-background-v1";

inline const std::array<double, 23>& short_third_background_table() {
    static const std::array<double, 23> values = {{
        0.631044623462888,
        0.798740555970754,
        0.871516755214203,
        0.909790998895813,
        0.932409348796827,
        0.946897478289427,
        0.956748305919545,
        0.963762352946784,
        0.968943676723512,
        0.972887790856707,
        0.975965955796033,
        0.978419377242092,
        0.980410309717141,
        0.982051191123765,
        0.983421966501677,
        0.984580768703256,
        0.985570714191511,
        0.986424348435262,
        0.987166626075007,
        0.987816953066893,
        0.988390613867726,
        0.988899786737841,
        0.989354277782287,
    }};
    return values;
}

inline double standard_tm_scale(int length) {
    if (length <= 0) {
        throw std::invalid_argument("TM-score scale requires positive length");
    }
    if (length <= 21) return 0.5;
    const double scale =
        1.24 * std::pow(static_cast<double>(length) - 15.0, 1.0 / 3.0) - 1.8;
    return scale < 0.5 ? 0.5 : scale;
}

inline int short_background_index(int length) {
    if (length < kShortMinLength || length > kShortMaxLength) {
        throw std::invalid_argument(
            "TM-short length is outside the defined range [3, 25]"
        );
    }
    return length - kShortMinLength;
}

inline double short_third_background(int length) {
    return short_third_background_table()[short_background_index(length)];
}

inline double short_rigid_background(int length) {
    return kShortTwoPointBackground + short_third_background(length);
}

inline double short_score(double raw_tm, int length) {
    if (!std::isfinite(raw_tm)) return raw_tm;
    const double background = short_rigid_background(length);
    const double effective_count = static_cast<double>(length) * raw_tm;
    const double signal = effective_count > background
        ? effective_count - background
        : 0.0;
    return signal / (static_cast<double>(length) - background);
}

struct TMScoreSettings {
    double d0;
    int minimum_fragment_length;
    int maximum_scale_count;
};

inline TMScoreSettings resolve_tm_score_settings(
    int length,
    TMScoreMode mode,
    int requested_minimum_fragment_length
) {
    if (length < 0) {
        throw std::invalid_argument("length must be non-negative");
    }
    if (requested_minimum_fragment_length < 2) {
        throw std::invalid_argument(
            "minimum_fragment_length must be at least 2"
        );
    }
    if (mode == TMScoreMode::Short) {
        short_background_index(length);
        if (requested_minimum_fragment_length != kShortMinimumFragmentLength) {
            throw std::invalid_argument(
                "TM-short requires minimum_fragment_length=2"
            );
        }
        return {kShortScoreD0, kShortMinimumFragmentLength, 0};
    }
    if (length == 0) {
        return {0.5, requested_minimum_fragment_length,
                kClassicMaximumScaleCount};
    }
    return {standard_tm_scale(length), requested_minimum_fragment_length,
            kClassicMaximumScaleCount};
}

}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
