// Panorama stitcher, CSC14120 Parallel Programming final project.
// V5: V4 with detection on FAST corners only.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v5.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V5: V4, but after the FAST test, detection works on a list of the corners
// instead of every pixel. Same use of memory and images as V4.
auto stitch_v5(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v5(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
