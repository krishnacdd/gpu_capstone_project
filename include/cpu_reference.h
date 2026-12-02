// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// CPU reference 2D convolution and output verification utilities.

#ifndef CUDA_BATCH_IMGPROC_INCLUDE_CPU_REFERENCE_H_
#define CUDA_BATCH_IMGPROC_INCLUDE_CPU_REFERENCE_H_

#include <cstdint>
#include <vector>

#include "common.h"

namespace imgproc {

// Applies 2D convolution on a single-channel 8-bit image on the CPU using
// clamped (replicated) boundary conditions. Returns elapsed time in ms.
double RunCpuConvolution(const ImageBuffer& input,
                         const FilterKernelSpec& kernel,
                         int iterations,
                         std::vector<uint8_t>* output);

// Computes Mean Absolute Error (MAE) between two 8-bit image buffers.
double ComputeMeanAbsoluteError(const std::vector<uint8_t>& reference,
                                const std::vector<uint8_t>& candidate);

}  // namespace imgproc

#endif  // CUDA_BATCH_IMGPROC_INCLUDE_CPU_REFERENCE_H_
