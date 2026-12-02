// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Custom CUDA kernels for 2D convolution (naive global memory, tiled shared
// memory with constant-memory filter weights, and multi-stream async batching).

#include "cuda_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace imgproc {

namespace {

__constant__ float d_const_kernel[kMaxKernelElements];

__device__ __forceinline__ int ClampCoord(int val, int max_val) {
  return val < 0 ? 0 : (val >= max_val ? max_val - 1 : val);
}

__device__ __forceinline__ uint8_t FloatToUint8(float value) {
  const float clamped = fminf(fmaxf(value, 0.0f), 255.0f);
  return static_cast<uint8_t>(rintf(clamped));
}

// Kernel 1: Naive global-memory 2D convolution.
// Every thread independently fetches (ksize * ksize) pixels from global memory.
__global__ void NaiveConvolve2DKernel(const uint8_t* __restrict__ src,
                                      uint8_t* __restrict__ dst,
                                      int width,
                                      int height,
                                      const float* __restrict__ kernel,
                                      int ksize) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  const int radius = ksize / 2;
  float sum = 0.0f;
  for (int ky = -radius; ky <= radius; ++ky) {
    const int sy = ClampCoord(y + ky, height);
    const int krow = (ky + radius) * ksize;
    for (int kx = -radius; kx <= radius; ++kx) {
      const int sx = ClampCoord(x + kx, width);
      sum += static_cast<float>(src[sy * width + sx]) *
             kernel[krow + (kx + radius)];
    }
  }
  dst[y * width + x] = FloatToUint8(sum);
}

// Kernel 2: Tiled shared-memory 2D convolution with constant-memory weights.
// Collaboratively loads a (kTileDim + 2 * radius)^2 tile into __shared__
// memory so neighboring threads reuse pixels without redundant global reads.
__global__ void TiledConvolve2DKernel(const uint8_t* __restrict__ src,
                                      uint8_t* __restrict__ dst,
                                      int width,
                                      int height,
                                      int ksize) {
  constexpr int kMaxRadius = kMaxKernelSize / 2;
  constexpr int kSharedDim = kTileDim + 2 * kMaxRadius;
  __shared__ float tile[kSharedDim][kSharedDim];

  const int radius = ksize / 2;
  const int shared_span = kTileDim + 2 * radius;
  const int tile_origin_x = blockIdx.x * kTileDim - radius;
  const int tile_origin_y = blockIdx.y * kTileDim - radius;

  // Cooperatively populate the shared tile including halo apron pixels.
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int num_threads = blockDim.x * blockDim.y;
  const int total_tile_elems = shared_span * shared_span;

  for (int idx = tid; idx < total_tile_elems; idx += num_threads) {
    const int ty = idx / shared_span;
    const int tx = idx % shared_span;
    const int gx = ClampCoord(tile_origin_x + tx, width);
    const int gy = ClampCoord(tile_origin_y + ty, height);
    tile[ty][tx] = static_cast<float>(src[gy * width + gx]);
  }

  __syncthreads();

  const int out_x = blockIdx.x * kTileDim + threadIdx.x;
  const int out_y = blockIdx.y * kTileDim + threadIdx.y;
  if (out_x >= width || out_y >= height) {
    return;
  }

  float sum = 0.0f;
  const int center_y = threadIdx.y + radius;
  const int center_x = threadIdx.x + radius;
  for (int ky = -radius; ky <= radius; ++ky) {
    const int krow = (ky + radius) * ksize;
    for (int kx = -radius; kx <= radius; ++kx) {
      sum += tile[center_y + ky][center_x + kx] *
             d_const_kernel[krow + (kx + radius)];
    }
  }
  dst[out_y * width + out_x] = FloatToUint8(sum);
}

}  // namespace

DeviceSummary QueryCudaDeviceSummary() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int runtime_ver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

  DeviceSummary summary;
  summary.device_name = prop.name;
  summary.compute_major = prop.major;
  summary.compute_minor = prop.minor;
  summary.multiprocessor_count = prop.multiProcessorCount;
  summary.total_global_mem_mb =
      static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
  summary.cuda_runtime_version = runtime_ver;
  return summary;
}

void UploadFilterToConstantMemory(const FilterKernelSpec& kernel) {
  CUDA_CHECK(cudaMemcpyToSymbol(d_const_kernel, kernel.weights.data(),
                                kernel.weights.size() * sizeof(float)));
}

double RunCudaNaiveConvolution(const ImageBuffer& input,
                               const FilterKernelSpec& kernel,
                               int iterations,
                               std::vector<uint8_t>* output) {
  const size_t num_bytes = static_cast<size_t>(input.width) * input.height;
  output->resize(num_bytes);

  uint8_t* d_src = nullptr;
  uint8_t* d_dst = nullptr;
  float* d_kernel = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, num_bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, num_bytes));
  CUDA_CHECK(cudaMalloc(&d_kernel, kernel.weights.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_kernel, kernel.weights.data(),
                        kernel.weights.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  const dim3 block(kTileDim, kTileDim);
  const dim3 grid((input.width + kTileDim - 1) / kTileDim,
                  (input.height + kTileDim - 1) / kTileDim);

  // Warm-up run to stabilize device clocks and JIT state.
  CUDA_CHECK(cudaMemcpy(d_src, input.pixels.data(), num_bytes,
                        cudaMemcpyHostToDevice));
  NaiveConvolve2DKernel<<<grid, block>>>(d_src, d_dst, input.width, input.height,
                                         d_kernel, kernel.kernel_size);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start_evt;
  cudaEvent_t stop_evt;
  CUDA_CHECK(cudaEventCreate(&start_evt));
  CUDA_CHECK(cudaEventCreate(&stop_evt));

  CUDA_CHECK(cudaEventRecord(start_evt));
  for (int iter = 0; iter < iterations; ++iter) {
    CUDA_CHECK(cudaMemcpy(d_src, input.pixels.data(), num_bytes,
                          cudaMemcpyHostToDevice));
    NaiveConvolve2DKernel<<<grid, block>>>(d_src, d_dst, input.width,
                                           input.height, d_kernel,
                                           kernel.kernel_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(output->data(), d_dst, num_bytes,
                          cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaEventRecord(stop_evt));
  CUDA_CHECK(cudaEventSynchronize(stop_evt));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_evt, stop_evt));

  CUDA_CHECK(cudaEventDestroy(start_evt));
  CUDA_CHECK(cudaEventDestroy(stop_evt));
  CUDA_CHECK(cudaFree(d_kernel));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFree(d_src));

  return static_cast<double>(elapsed_ms) / static_cast<double>(iterations);
}

double RunCudaTiledConvolution(const ImageBuffer& input,
                               const FilterKernelSpec& kernel,
                               int iterations,
                               std::vector<uint8_t>* output) {
  const size_t num_bytes = static_cast<size_t>(input.width) * input.height;
  output->resize(num_bytes);

  UploadFilterToConstantMemory(kernel);

  uint8_t* d_src = nullptr;
  uint8_t* d_dst = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, num_bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, num_bytes));

  const dim3 block(kTileDim, kTileDim);
  const dim3 grid((input.width + kTileDim - 1) / kTileDim,
                  (input.height + kTileDim - 1) / kTileDim);

  // Warm-up run.
  CUDA_CHECK(cudaMemcpy(d_src, input.pixels.data(), num_bytes,
                        cudaMemcpyHostToDevice));
  TiledConvolve2DKernel<<<grid, block>>>(d_src, d_dst, input.width, input.height,
                                         kernel.kernel_size);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start_evt;
  cudaEvent_t stop_evt;
  CUDA_CHECK(cudaEventCreate(&start_evt));
  CUDA_CHECK(cudaEventCreate(&stop_evt));

  CUDA_CHECK(cudaEventRecord(start_evt));
  for (int iter = 0; iter < iterations; ++iter) {
    CUDA_CHECK(cudaMemcpy(d_src, input.pixels.data(), num_bytes,
                          cudaMemcpyHostToDevice));
    TiledConvolve2DKernel<<<grid, block>>>(d_src, d_dst, input.width,
                                           input.height, kernel.kernel_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(output->data(), d_dst, num_bytes,
                          cudaMemcpyDeviceToHost));
  }
  CUDA_CHECK(cudaEventRecord(stop_evt));
  CUDA_CHECK(cudaEventSynchronize(stop_evt));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_evt, stop_evt));

  CUDA_CHECK(cudaEventDestroy(start_evt));
  CUDA_CHECK(cudaEventDestroy(stop_evt));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFree(d_src));

  return static_cast<double>(elapsed_ms) / static_cast<double>(iterations);
}

double RunCudaMultiStreamBatch(const std::vector<ImageBuffer>& inputs,
                               const FilterKernelSpec& kernel,
                               int num_streams,
                               int iterations,
                               std::vector<std::vector<uint8_t>>* outputs,
                               std::vector<double>* per_image_ms) {
  const size_t num_images = inputs.size();
  outputs->assign(num_images, {});
  per_image_ms->assign(num_images, 0.0);
  if (num_images == 0) {
    return 0.0;
  }

  UploadFilterToConstantMemory(kernel);

  const int stream_count = std::max(1, std::min<int>(num_streams, num_images));
  size_t max_bytes = 0;
  int64_t total_batch_pixels = 0;
  for (size_t i = 0; i < num_images; ++i) {
    const size_t bytes =
        static_cast<size_t>(inputs[i].width) * inputs[i].height;
    max_bytes = std::max(max_bytes, bytes);
    total_batch_pixels += static_cast<int64_t>(bytes);
    (*outputs)[i].resize(bytes);
  }

  std::vector<cudaStream_t> streams(stream_count);
  std::vector<uint8_t*> d_src_bufs(stream_count, nullptr);
  std::vector<uint8_t*> d_dst_bufs(stream_count, nullptr);
  std::vector<uint8_t*> h_pinned_in(num_images, nullptr);
  std::vector<uint8_t*> h_pinned_out(num_images, nullptr);

  for (int s = 0; s < stream_count; ++s) {
    CUDA_CHECK(cudaStreamCreate(&streams[s]));
    CUDA_CHECK(cudaMalloc(&d_src_bufs[s], max_bytes));
    CUDA_CHECK(cudaMalloc(&d_dst_bufs[s], max_bytes));
  }

  // Stage inputs in page-locked host memory so cudaMemcpyAsync overlaps DMA
  // transfers with kernel execution across CUDA streams.
  for (size_t i = 0; i < num_images; ++i) {
    const size_t bytes = inputs[i].pixels.size();
    CUDA_CHECK(cudaMallocHost(&h_pinned_in[i], bytes));
    CUDA_CHECK(cudaMallocHost(&h_pinned_out[i], bytes));
    std::memcpy(h_pinned_in[i], inputs[i].pixels.data(), bytes);
  }

  auto dispatch_batch = [&]() {
    for (size_t i = 0; i < num_images; ++i) {
      const int s = static_cast<int>(i % stream_count);
      const size_t bytes = inputs[i].pixels.size();
      const dim3 block(kTileDim, kTileDim);
      const dim3 grid((inputs[i].width + kTileDim - 1) / kTileDim,
                      (inputs[i].height + kTileDim - 1) / kTileDim);

      CUDA_CHECK(cudaMemcpyAsync(d_src_bufs[s], h_pinned_in[i], bytes,
                                 cudaMemcpyHostToDevice, streams[s]));
      TiledConvolve2DKernel<<<grid, block, 0, streams[s]>>>(
          d_src_bufs[s], d_dst_bufs[s], inputs[i].width, inputs[i].height,
          kernel.kernel_size);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(h_pinned_out[i], d_dst_bufs[s], bytes,
                                 cudaMemcpyDeviceToHost, streams[s]));
    }
    for (int s = 0; s < stream_count; ++s) {
      CUDA_CHECK(cudaStreamSynchronize(streams[s]));
    }
  };

  // Warm-up batch pass.
  dispatch_batch();

  const auto start_wall = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    dispatch_batch();
  }
  const auto end_wall = std::chrono::steady_clock::now();

  const std::chrono::duration<double, std::milli> total_ms =
      end_wall - start_wall;
  const double avg_batch_ms = total_ms.count() / static_cast<double>(iterations);

  for (size_t i = 0; i < num_images; ++i) {
    const size_t bytes = inputs[i].pixels.size();
    std::memcpy((*outputs)[i].data(), h_pinned_out[i], bytes);
    const double weight =
        static_cast<double>(bytes) / static_cast<double>(total_batch_pixels);
    (*per_image_ms)[i] = avg_batch_ms * weight;
  }

  for (size_t i = 0; i < num_images; ++i) {
    CUDA_CHECK(cudaFreeHost(h_pinned_out[i]));
    CUDA_CHECK(cudaFreeHost(h_pinned_in[i]));
  }
  for (int s = 0; s < stream_count; ++s) {
    CUDA_CHECK(cudaFree(d_dst_bufs[s]));
    CUDA_CHECK(cudaFree(d_src_bufs[s]));
    CUDA_CHECK(cudaStreamDestroy(streams[s]));
  }

  return avg_batch_ms;
}

}  // namespace imgproc
