// Panorama stitcher, CSC14120 Parallel Programming final project.
// CUDA helpers shared by the GPU versions: error checks, device buffers, copies
// and kernel launches, all reported to a Probe so a profiler can time them.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - NVIDIA. CUDA C++ Programming Guide; CUDA Runtime API reference.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

// Exits with CUDA's message if a runtime call failed.
inline auto check(cudaError_t status, const char* what) -> void {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(status));
  std::exit(1);
}

// Parts of the pipeline a profiler reports separately.
enum class Stage : int32_t {
  kUpload,            // input images to the GPU
  kPreprocess,        // 1
  kDetect,            // 2
  kDownloadFeatures,  // whatever the stages still on the CPU need
  kDescribe,          // 3
  kMatch,             // 4
  kRansac,            // 5
  kWarpSetup,         // 6a
  kWarp,              // 6b
  kDownloadPanorama,
  kRelease,  // freeing device memory
  kCount,
};

enum class OpKind : int32_t { kKernel, kCopy, kAlloc, kFree };

// Told about every stage and every CUDA operation. This one ignores them, so
// an unprofiled run pays only for the empty calls.
struct Probe {
  virtual ~Probe() = default;
  virtual auto begin_stage(Stage) -> void {}  // ends the previous stage
  virtual auto end_stages() -> void {}
  virtual auto begin_op(OpKind, const char* /*name*/, uint64_t /*bytes*/) -> void {}
  virtual auto end_op() -> void {}
};

// Uninitialized device array. Frees itself; move-only.
template <class T>
class DeviceBuffer {
 public:
  // Holds at least one element, so get() is never null.
  DeviceBuffer(Probe& probe, uint64_t count) : probe_(&probe), bytes_((count ? count : 1) * sizeof(T)) {
    probe.begin_op(OpKind::kAlloc, "cudaMalloc", bytes_);
    check(cudaMalloc(&data_, bytes_), "cudaMalloc");
    probe.end_op();
  }
  DeviceBuffer(DeviceBuffer&& other) noexcept 
      : probe_(other.probe_), bytes_(other.bytes_), data_(std::exchange(other.data_, nullptr)) {}
  auto operator=(DeviceBuffer&& other) noexcept -> DeviceBuffer& {
    std::swap(probe_, other.probe_);
    std::swap(bytes_, other.bytes_);
    std::swap(data_, other.data_);
    return *this;
  }
  ~DeviceBuffer() {
    if (!data_) return;
    probe_->begin_op(OpKind::kFree, "cudaFree", bytes_);
    check(cudaFree(data_), "cudaFree");
    probe_->end_op();
  }

  auto get() const -> T* { return data_; }

 private:
  Probe* probe_;
  uint64_t bytes_;
  T* data_ = nullptr;
};

template <class T>
auto upload(Probe& probe, const char* name, T* device, const T* host, uint64_t count) -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T));
  check(cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice), name);
  probe.end_op();
}

// Waits for the launches before it, so the data is complete.
template <class T>
auto download(Probe& probe, const char* name, T* host, const T* device, uint64_t count) -> void {
  probe.begin_op(OpKind::kCopy, name, count * sizeof(T));
  check(cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost), name);
  probe.end_op();
}

template <class T>
auto clear(Probe& probe, const char* name, T* device, uint64_t count) -> void {
  probe.begin_op(OpKind::kKernel, name, count * sizeof(T));
  check(cudaMemset(device, 0, count * sizeof(T)), name);
  probe.end_op();
}

// Launches kernel(args...) on `blocks` blocks of `threads` threads.
template <class... Params, class... Args>
auto launch(Probe& probe, const char* name, void (*kernel)(Params...), uint32_t blocks, uint32_t threads, Args... args)
    -> void {
  probe.begin_op(OpKind::kKernel, name, 0);
  kernel<<<blocks, threads>>>(args...);
  check(cudaGetLastError(), name);
  probe.end_op();
}

// One thread per item: launches kernel(n, args...) on enough blocks of `threads`
// threads for n of them. Each thread handles item item_index() if that is below n.
template <class... Params, class... Args>
auto launch_per_item(Probe& probe, const char* name, uint32_t threads, void (*kernel)(uint32_t, Params...), uint32_t n,
                     Args... args) -> void {
  if (n == 0) return;
  launch(probe, name, kernel, (n + threads - 1) / threads, threads, n, args...);
}

// Block size for pixels, where there are always enough to fill the GPU.
inline constexpr auto kThreadsPerBlock = uint32_t{256};

template <class... Params, class... Args>
auto launch_per_item(Probe& probe, const char* name, void (*kernel)(uint32_t, Params...), uint32_t n, Args... args)
    -> void {
  launch_per_item(probe, name, kThreadsPerBlock, kernel, n, args...);
}

__device__ inline auto item_index() -> uint32_t {
  return blockIdx.x * blockDim.x + threadIdx.x;
}
