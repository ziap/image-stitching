#pragma once

#include "common.h"

// V0: sequential single-threaded reference implementation.
auto stitch_v0(ImageView images[2]) -> std::optional<OwnedImage>;
