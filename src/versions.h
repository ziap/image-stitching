// Panorama stitcher, CSC14120 Parallel Programming final project.
// Every pipeline version, indexed by its number.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - None.

#pragma once

#include <cstdint>
#include <iterator>

#include "common.h"
#include "v0.h"
#ifdef STITCH_CUDA  // set by build.sh when nvcc is available
#include "v1.h"
#include "v2.h"
#include "v3.h"
#endif

inline constexpr StitchFn kVersions[] = {
    stitch_v0,
#ifdef STITCH_CUDA
    stitch_v1,
    stitch_v2,
    stitch_v3,
#endif
};
inline constexpr auto kVersionCount = (int32_t)std::size(kVersions);
