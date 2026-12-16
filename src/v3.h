// Panorama stitcher, CSC14120 Parallel Programming final project.
// V3: V2 with its memory reused between runs.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - See src/v3.cu.

#pragma once

#include "common.h"

struct Probe;  // cuda_util.h

// V3: V2, but device buffers and the panorama's host memory come from a pool
// that outlives the call. The first call for an image size fills the pool.
// Drop a panorama before the next call, or that call allocates another.
auto stitch_v3(ImageView images[2]) -> std::optional<OwnedImage>;

// The same, reporting every stage and CUDA operation to `probe`.
auto stitch_v3(ImageView images[2], Probe& probe) -> std::optional<OwnedImage>;
