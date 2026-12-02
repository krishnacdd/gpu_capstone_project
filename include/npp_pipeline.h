// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Stream-aware NVIDIA Performance Primitives (NPP) 2D convolution pipeline.

#ifndef CUDA_BATCH_IMGPROC_INCLUDE_NPP_PIPELINE_H_
#define CUDA_BATCH_IMGPROC_INCLUDE_NPP_PIPELINE_H_

#include <cstdint>
#include <vector>

#include "common.h"

namespace imgproc {

// Runs 2D convolution using NVIDIA Performance Primitives
// (`nppiFilterBorder32f_8u_C1R_Ctx`) with border replication on a single image.
// Returns total execution time (H2D + NPP filter + D2H) in milliseconds.
double RunNppConvolution(const ImageBuffer& input,
                         const FilterKernelSpec& kernel,
                         int iterations,
                         std::vector<uint8_t>* output);

}  // namespace imgproc

#endif  // CUDA_BATCH_IMGPROC_INCLUDE_NPP_PIPELINE_H_
