// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// NVIDIA Performance Primitives (NPP) stream-aware 2D convolution pipeline.

#include "npp_pipeline.h"

#include <cuda_runtime.h>
#include <nppcore.h>
#include <nppi_filtering_functions.h>

#include <cstdint>
#include <vector>

namespace imgproc {

double RunNppConvolution(const ImageBuffer& input,
                         const FilterKernelSpec& kernel,
                         int iterations,
                         std::vector<uint8_t>* output) {
  const int width = input.width;
  const int height = input.height;
  const size_t num_bytes = static_cast<size_t>(width) * height;
  output->resize(num_bytes);

  Npp8u* d_src = nullptr;
  Npp8u* d_dst = nullptr;
  Npp32f* d_kernel = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, num_bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, num_bytes));
  CUDA_CHECK(cudaMalloc(&d_kernel, kernel.weights.size() * sizeof(Npp32f)));
  CUDA_CHECK(cudaMemcpy(d_kernel, kernel.weights.data(),
                        kernel.weights.size() * sizeof(Npp32f),
                        cudaMemcpyHostToDevice));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  NppStreamContext npp_ctx{};
  NPP_CHECK(nppGetStreamContext(&npp_ctx));
  npp_ctx.hStream = stream;

  const NppiSize src_size{width, height};
  const NppiPoint src_offset{0, 0};
  const NppiSize roi_size{width, height};
  const NppiSize kernel_size{kernel.kernel_size, kernel.kernel_size};
  const NppiPoint anchor{kernel.kernel_size / 2, kernel.kernel_size / 2};

  // Warm-up pass.
  CUDA_CHECK(cudaMemcpyAsync(d_src, input.pixels.data(), num_bytes,
                             cudaMemcpyHostToDevice, stream));
  NPP_CHECK(nppiFilterBorder32f_8u_C1R_Ctx(
      d_src, width, src_size, src_offset, d_dst, width, roi_size, d_kernel,
      kernel_size, anchor, NPP_BORDER_REPLICATE, npp_ctx));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaEvent_t start_evt;
  cudaEvent_t stop_evt;
  CUDA_CHECK(cudaEventCreate(&start_evt));
  CUDA_CHECK(cudaEventCreate(&stop_evt));

  CUDA_CHECK(cudaEventRecord(start_evt, stream));
  for (int iter = 0; iter < iterations; ++iter) {
    CUDA_CHECK(cudaMemcpyAsync(d_src, input.pixels.data(), num_bytes,
                               cudaMemcpyHostToDevice, stream));
    NPP_CHECK(nppiFilterBorder32f_8u_C1R_Ctx(
        d_src, width, src_size, src_offset, d_dst, width, roi_size, d_kernel,
        kernel_size, anchor, NPP_BORDER_REPLICATE, npp_ctx));
    CUDA_CHECK(cudaMemcpyAsync(output->data(), d_dst, num_bytes,
                               cudaMemcpyDeviceToHost, stream));
  }
  CUDA_CHECK(cudaEventRecord(stop_evt, stream));
  CUDA_CHECK(cudaEventSynchronize(stop_evt));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_evt, stop_evt));

  CUDA_CHECK(cudaEventDestroy(start_evt));
  CUDA_CHECK(cudaEventDestroy(stop_evt));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_kernel));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFree(d_src));

  return static_cast<double>(elapsed_ms) / static_cast<double>(iterations);
}

}  // namespace imgproc
