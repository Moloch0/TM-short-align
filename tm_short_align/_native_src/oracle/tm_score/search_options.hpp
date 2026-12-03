#pragma once

namespace tm_short_align_pkg {
namespace oracle {
namespace tm_score {

enum class TMScaleOrder {
    CoarseToFine,
    FineToCoarse,
};

enum class TMScaleStride {
    One,
    Half,
    Full,
};

enum class TMSeedPoseInit {
    Kabsch,
    Pca,
};

}  // namespace tm_score
}  // namespace oracle
}  // namespace tm_short_align_pkg
