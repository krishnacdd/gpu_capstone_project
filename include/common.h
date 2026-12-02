// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Shared types, configuration structures, and CUDA/NPP error-checking macros.

#ifndef CUDA_BATCH_IMGPROC_INCLUDE_COMMON_H_
#define CUDA_BATCH_IMGPROC_INCLUDE_COMMON_H_

#include <cuda_runtime.h>
#include <nppdefs.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t err__ = (call);                                        \
    if (err__ != cudaSuccess) {                                              \
      std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ << " - "  \
                << cudaGetErrorString(err__) << " (" << err__ << ")\n";      \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (false)

#define NPP_CHECK(call)                                                      \
  do {                                                                       \
    const NppStatus status__ = (call);                                       \
    if (status__ != NPP_SUCCESS) {                                           \
      std::cerr << "NPP Error at " << __FILE__ << ":" << __LINE__            \
                << " - status code " << status__ << "\n";                    \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (false)

namespace imgproc {

constexpr int kMaxKernelSize = 5;
constexpr int kMaxKernelElements = kMaxKernelSize * kMaxKernelSize;
constexpr int kTileDim = 16;

enum class FilterType {
  kGaussian,
  kBox,
  kSharpen,
  kLaplacian,
};

enum class ExecutionMode {
  kAll,
  kCpu,
  kNaive,
  kTiled,
  kStreams,
  kNpp,
};

struct FilterKernelSpec {
  std::string name;
  int kernel_size;
  std::vector<float> weights;
};

struct PipelineConfig {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string csv_path = "results/benchmark_metrics.csv";
  std::string summary_csv_path = "results/summary_report.csv";
  FilterType filter = FilterType::kGaussian;
  ExecutionMode mode = ExecutionMode::kAll;
  int num_streams = 4;
  int iterations = 3;
  bool verify = true;
  bool save_comparisons = true;
};

struct ImageBuffer {
  std::string filename;
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

struct ImageTimingRow {
  std::string filename;
  int width = 0;
  int height = 0;
  int64_t total_pixels = 0;
  double cpu_ms = 0.0;
  double naive_ms = 0.0;
  double tiled_ms = 0.0;
  double streams_ms = 0.0;
  double npp_ms = 0.0;
  double naive_mae = 0.0;
  double tiled_mae = 0.0;
  double streams_mae = 0.0;
  double npp_mae = 0.0;
};

struct DeviceSummary {
  std::string device_name;
  int compute_major = 0;
  int compute_minor = 0;
  int multiprocessor_count = 0;
  double total_global_mem_mb = 0.0;
  int cuda_runtime_version = 0;
};

inline FilterKernelSpec GetFilterKernelSpec(FilterType filter) {
  switch (filter) {
    case FilterType::kGaussian:
      return {"gaussian_5x5",
              5,
              {
                  1.0f / 273.0f,  4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f,
                  1.0f / 273.0f,  4.0f / 273.0f,  16.0f / 273.0f, 26.0f / 273.0f,
                  16.0f / 273.0f, 4.0f / 273.0f,  7.0f / 273.0f,  26.0f / 273.0f,
                  41.0f / 273.0f, 26.0f / 273.0f, 7.0f / 273.0f,  4.0f / 273.0f,
                  16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
                  1.0f / 273.0f,  4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f,
                  1.0f / 273.0f,
              }};
    case FilterType::kBox:
      return {"box_5x5", 5, std::vector<float>(25, 1.0f / 25.0f)};
    case FilterType::kSharpen:
      return {"sharpen_3x3",
              3,
              {0.0f, -1.0f, 0.0f, -1.0f, 5.0f, -1.0f, 0.0f, -1.0f, 0.0f}};
    case FilterType::kLaplacian:
      return {"laplacian_3x3",
              3,
              {0.0f, 1.0f, 0.0f, 1.0f, -4.0f, 1.0f, 0.0f, 1.0f, 0.0f}};
  }
  throw std::invalid_argument("Unsupported filter type");
}

inline FilterType ParseFilterType(const std::string& value) {
  if (value == "gaussian") return FilterType::kGaussian;
  if (value == "box") return FilterType::kBox;
  if (value == "sharpen") return FilterType::kSharpen;
  if (value == "laplacian") return FilterType::kLaplacian;
  throw std::invalid_argument("Unknown filter: " + value);
}

inline ExecutionMode ParseExecutionMode(const std::string& value) {
  if (value == "all") return ExecutionMode::kAll;
  if (value == "cpu") return ExecutionMode::kCpu;
  if (value == "naive") return ExecutionMode::kNaive;
  if (value == "tiled") return ExecutionMode::kTiled;
  if (value == "streams") return ExecutionMode::kStreams;
  if (value == "npp") return ExecutionMode::kNpp;
  throw std::invalid_argument("Unknown mode: " + value);
}

}  // namespace imgproc

#endif  // CUDA_BATCH_IMGPROC_INCLUDE_COMMON_H_
