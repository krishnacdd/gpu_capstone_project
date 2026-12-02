// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// Deterministic multi-resolution synthetic image dataset generator using OpenCV.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct ImageSpec {
  int width;
  int height;
  int pattern_type;
  std::string label;
};

void RenderMandelbrot(cv::Mat* img, uint32_t seed) {
  const int rows = img->rows;
  const int cols = img->cols;
  const double zoom = 1.0 + static_cast<double>(seed % 5) * 0.35;
  const double cx_offset = -0.55 + static_cast<double>(seed % 3) * 0.08;
  const double cy_offset = -0.15 + static_cast<double>((seed / 2) % 3) * 0.1;
  constexpr int kMaxIter = 64;

  for (int y = 0; y < rows; ++y) {
    uint8_t* row_ptr = img->ptr<uint8_t>(y);
    const double imag0 =
        (static_cast<double>(y) / rows - 0.5) * (2.6 / zoom) + cy_offset;
    for (int x = 0; x < cols; ++x) {
      const double real0 =
          (static_cast<double>(x) / cols - 0.5) * (3.2 / zoom) + cx_offset;
      double zr = 0.0;
      double zi = 0.0;
      int iter = 0;
      while (zr * zr + zi * zi <= 4.0 && iter < kMaxIter) {
        const double zr_next = zr * zr - zi * zi + real0;
        zi = 2.0 * zr * zi + imag0;
        zr = zr_next;
        ++iter;
      }
      const double norm = static_cast<double>(iter) / kMaxIter;
      const uint8_t val =
          static_cast<uint8_t>(std::clamp(norm * 255.0, 0.0, 255.0));
      row_ptr[x] = val;
    }
  }
}

void RenderZonePlate(cv::Mat* img, uint32_t seed) {
  const int rows = img->rows;
  const int cols = img->cols;
  const double cx = cols * 0.5;
  const double cy = rows * 0.5;
  const double freq = 0.025 + static_cast<double>(seed % 4) * 0.008;

  for (int y = 0; y < rows; ++y) {
    uint8_t* row_ptr = img->ptr<uint8_t>(y);
    const double dy = static_cast<double>(y) - cy;
    for (int x = 0; x < cols; ++x) {
      const double dx = static_cast<double>(x) - cx;
      const double r2 = (dx * dx + dy * dy) / static_cast<double>(cols);
      const double wave = 0.5 + 0.5 * std::cos(freq * r2 * kPi);
      row_ptr[x] = static_cast<uint8_t>(std::clamp(wave * 255.0, 0.0, 255.0));
    }
  }
}

void RenderGeometricScene(cv::Mat* img, uint32_t seed) {
  img->setTo(cv::Scalar(24));
  const int rows = img->rows;
  const int cols = img->cols;
  const int tile = 32 + static_cast<int>(seed % 3) * 16;

  for (int y = 0; y < rows; ++y) {
    uint8_t* row_ptr = img->ptr<uint8_t>(y);
    for (int x = 0; x < cols; ++x) {
      const bool check = ((x / tile) + (y / tile)) % 2 == 0;
      row_ptr[x] = check ? 210 : 45;
    }
  }

  cv::circle(*img, cv::Point(cols / 2, rows / 2), std::min(cols, rows) / 4,
             cv::Scalar(255), 6, cv::LINE_AA);
  cv::rectangle(*img, cv::Point(cols / 6, rows / 6),
                cv::Point(cols * 5 / 6, rows * 5 / 6), cv::Scalar(128), 4);
  cv::line(*img, cv::Point(0, 0), cv::Point(cols - 1, rows - 1),
           cv::Scalar(240), 3, cv::LINE_AA);
  cv::line(*img, cv::Point(cols - 1, 0), cv::Point(0, rows - 1),
           cv::Scalar(240), 3, cv::LINE_AA);
  cv::putText(*img, "CUDA CAPSTONE " + std::to_string(cols) + "x" +
                        std::to_string(rows),
              cv::Point(cols / 10, rows / 2), cv::FONT_HERSHEY_SIMPLEX,
              std::max(1.0, cols / 900.0), cv::Scalar(15), 4, cv::LINE_AA);
}

void RenderNoisyTerrain(cv::Mat* img, uint32_t seed) {
  const int rows = img->rows;
  const int cols = img->cols;
  std::mt19937 rng(seed + 1337U);
  std::normal_distribution<double> noise(0.0, 18.0);

  for (int y = 0; y < rows; ++y) {
    uint8_t* row_ptr = img->ptr<uint8_t>(y);
    const double ny = static_cast<double>(y) / rows;
    for (int x = 0; x < cols; ++x) {
      const double nx = static_cast<double>(x) / cols;
      const double signal =
          127.5 +
          55.0 * std::sin(2.0 * kPi * (4.0 * nx + 2.0 * ny)) +
          40.0 * std::cos(2.0 * kPi * (7.0 * nx - 5.0 * ny)) +
          noise(rng);
      row_ptr[x] = static_cast<uint8_t>(std::clamp(signal, 0.0, 255.0));
    }
  }
}

void PrintUsage(const char* prog_name) {
  std::cout << "Usage: " << prog_name
            << " [--output-dir DIR] [--count N]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string output_dir = "data/input";
  int count = 16;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--output-dir" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--count" && i + 1 < argc) {
      count = std::stoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return 1;
    }
  }

  std::filesystem::create_directories(output_dir);

  const std::vector<std::pair<int, int>> resolutions = {
      {1024, 1024}, {1280, 720}, {1920, 1080}, {2048, 2048}};
  const std::vector<std::string> pattern_names = {
      "mandelbrot", "zoneplate", "geometric", "noisy_terrain"};

  for (int idx = 0; idx < count; ++idx) {
    const auto& res = resolutions[idx % resolutions.size()];
    const int pattern = (idx / resolutions.size()) % 4;

    cv::Mat image(res.second, res.first, CV_8UC1);
    switch (pattern) {
      case 0:
        RenderMandelbrot(&image, static_cast<uint32_t>(idx));
        break;
      case 1:
        RenderZonePlate(&image, static_cast<uint32_t>(idx));
        break;
      case 2:
        RenderGeometricScene(&image, static_cast<uint32_t>(idx));
        break;
      default:
        RenderNoisyTerrain(&image, static_cast<uint32_t>(idx));
        break;
    }

    std::ostringstream filename;
    filename << "img_" << std::setw(2) << std::setfill('0') << (idx + 1) << "_"
             << pattern_names[pattern] << "_" << res.first << "x" << res.second
             << ".png";
    const std::filesystem::path out_path =
        std::filesystem::path(output_dir) / filename.str();

    if (!cv::imwrite(out_path.string(), image)) {
      std::cerr << "Failed to write image: " << out_path << "\n";
      return 1;
    }
    std::cout << "Generated " << out_path.string() << " (" << res.first << "x"
              << res.second << ")\n";
  }

  std::cout << "Successfully generated " << count << " test images in "
            << output_dir << "\n";
  return 0;
}
