// Panorama stitcher, CSC14120 Parallel Programming final project.
// V3: V2 with its memory reused between runs. With 4K images, V2 spent more time
// on memory than on kernels: allocating and freeing device buffers, and copying
// the panorama into newly allocated host memory, whose pages the system has to
// map during the copy. The kernels are V2's.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - NVIDIA. CUDA C++ Programming Guide, page-locked host memory.

#include "v3.h"

#include "cuda_util.h"
#include "v2.h"

namespace {

// Never destroyed: CUDA may already be shut down when static objects are, and
// the process is about to release the memory anyway.
auto memory_pool() -> MemoryPool& {
  static auto& pool = *new MemoryPool;
  return pool;
}

}  // namespace

auto stitch_v3(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = stitch_v2(images, probe);
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v3(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v3(images, probe);
}
