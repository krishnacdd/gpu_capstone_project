// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Custom CUDA 2D convolution runners: Naive global-memory, Tiled shared-memory,
// and asynchronous Multi-Stream pinned-memory batch execution.

#ifndef CUDA_BATCH_IMGPROC_INCLUDE_CUDA_KERNELS_H_
#define CUDA_BATCH_IMGPROC_INCLUDE_CUDA_KERNELS_H_

#include <cstdint>
#include <vector>

#include "common.h"

namespace imgproc {

// Queries properties of CUDA device 0.
DeviceSummary QueryCudaDeviceSummary();

// Uploads filter weights to GPU constant memory.
void UploadFilterToConstantMemory(const FilterKernelSpec& kernel);

// Runs naive global-memory 2D convolution on a single image.
// Returns total GPU execution time (H2D + kernel + D2H) in milliseconds.
double RunCudaNaiveConvolution(const ImageBuffer& input,
                               const FilterKernelSpec& kernel,
                               int iterations,
                               std::vector<uint8_t>* output);

// Runs tiled shared-memory + constant-memory 2D convolution on a single image.
// Returns total GPU execution time (H2D + kernel + D2H) in milliseconds.
double RunCudaTiledConvolution(const ImageBuffer& input,
                               const FilterKernelSpec& kernel,
                               int iterations,
                               std::vector<uint8_t>* output);

// Runs the tiled shared-memory kernel concurrently across a batch of images
// using `num_streams` CUDA streams and pinned host memory (`cudaMallocHost`).
// Populates per-image timings (amortized/per-stream) and returns total wall
// time in milliseconds for the entire batch.
double RunCudaMultiStreamBatch(const std::vector<ImageBuffer>& inputs,
                               const FilterKernelSpec& kernel,
                               int num_streams,
                               int iterations,
                               std::vector<std::vector<uint8_t>>* outputs,
                               std::vector<double>* per_image_ms);

}  // namespace imgproc

#endif  // CUDA_BATCH_IMGPROC_INCLUDE_CUDA_KERNELS_H_
