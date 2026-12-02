// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Single-threaded CPU reference 2D convolution and verification metrics.

#include "cpu_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace imgproc {

double RunCpuConvolution(const ImageBuffer& input,
                         const FilterKernelSpec& kernel,
                         int iterations,
                         std::vector<uint8_t>* output) {
  const int width = input.width;
  const int height = input.height;
  const int ksize = kernel.kernel_size;
  const int radius = ksize / 2;
  const std::vector<float>& weights = kernel.weights;

  output->assign(static_cast<size_t>(width) * height, 0);

  const auto start_time = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float sum = 0.0f;
        for (int ky = -radius; ky <= radius; ++ky) {
          const int sy = std::clamp(y + ky, 0, height - 1);
          const int krow = (ky + radius) * ksize;
          for (int kx = -radius; kx <= radius; ++kx) {
            const int sx = std::clamp(x + kx, 0, width - 1);
            const float pixel = static_cast<float>(
                input.pixels[static_cast<size_t>(sy) * width + sx]);
            sum += pixel * weights[krow + (kx + radius)];
          }
        }
        const float clamped = std::clamp(sum, 0.0f, 255.0f);
        (*output)[static_cast<size_t>(y) * width + x] =
            static_cast<uint8_t>(std::lround(clamped));
      }
    }
  }
  const auto end_time = std::chrono::steady_clock::now();

  const std::chrono::duration<double, std::milli> elapsed =
      end_time - start_time;
  return elapsed.count() / static_cast<double>(iterations);
}

double ComputeMeanAbsoluteError(const std::vector<uint8_t>& reference,
                                const std::vector<uint8_t>& candidate) {
  if (reference.empty() || reference.size() != candidate.size()) {
    return -1.0;
  }
  double total_abs_diff = 0.0;
  for (size_t i = 0; i < reference.size(); ++i) {
    const int diff =
        static_cast<int>(reference[i]) - static_cast<int>(candidate[i]);
    total_abs_diff += static_cast<double>(std::abs(diff));
  }
  return total_abs_diff / static_cast<double>(reference.size());
}

}  // namespace imgproc
