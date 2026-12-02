// Copyright 2026 CUDA Batch Image Processing Capstone Project.
// CLI entry point for batch GPU image processing, benchmarking, and reporting.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common.h"
#include "cpu_reference.h"
#include "cuda_kernels.h"
#include "npp_pipeline.h"

namespace {

namespace fs = std::filesystem;

bool HasSupportedImageExtension(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
         ext == ".tif" || ext == ".tiff";
}

void PrintUsage(const char* prog_name) {
  std::cout
      << "Usage: " << prog_name << " [OPTIONS]\n\n"
      << "Options:\n"
      << "  --input-dir DIR        Input directory of images "
         "(default: data/input)\n"
      << "  --output-dir DIR       Output directory for filtered images "
         "(default: data/output)\n"
      << "  --csv PATH             Per-image benchmark CSV "
         "(default: results/benchmark_metrics.csv)\n"
      << "  --summary-csv PATH     Batch summary CSV "
         "(default: results/summary_report.csv)\n"
      << "  --filter NAME          Filter: gaussian|box|sharpen|laplacian "
         "(default: gaussian)\n"
      << "  --mode NAME            Mode: all|cpu|naive|tiled|streams|npp "
         "(default: all)\n"
      << "  --streams N            Number of CUDA streams for batch mode "
         "(default: 4)\n"
      << "  --iterations N         Timed iterations per image/batch "
         "(default: 3)\n"
      << "  --verify               Verify GPU outputs against CPU (default)\n"
      << "  --no-verify            Skip CPU reference verification\n"
      << "  --save-comparisons     Save side-by-side comparison PNGs (default)\n"
      << "  --no-comparisons       Only save filtered output images\n"
      << "  -h, --help             Show this help message\n";
}

bool ParseArgs(int argc, char* argv[], imgproc::PipelineConfig* config) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--input-dir" && i + 1 < argc) {
      config->input_dir = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      config->output_dir = argv[++i];
    } else if (arg == "--csv" && i + 1 < argc) {
      config->csv_path = argv[++i];
    } else if (arg == "--summary-csv" && i + 1 < argc) {
      config->summary_csv_path = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      config->filter = imgproc::ParseFilterType(argv[++i]);
    } else if (arg == "--mode" && i + 1 < argc) {
      config->mode = imgproc::ParseExecutionMode(argv[++i]);
    } else if (arg == "--streams" && i + 1 < argc) {
      config->num_streams = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--iterations" && i + 1 < argc) {
      config->iterations = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--verify") {
      config->verify = true;
    } else if (arg == "--no-verify") {
      config->verify = false;
    } else if (arg == "--save-comparisons") {
      config->save_comparisons = true;
    } else if (arg == "--no-comparisons") {
      config->save_comparisons = false;
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  return true;
}

std::vector<imgproc::ImageBuffer> LoadImagesFromDir(
    const std::string& input_dir) {
  if (!fs::exists(input_dir) || !fs::is_directory(input_dir)) {
    std::cerr << "Input directory does not exist: " << input_dir << "\n";
    std::exit(EXIT_FAILURE);
  }

  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(input_dir)) {
    if (entry.is_regular_file() && HasSupportedImageExtension(entry.path())) {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());

  std::vector<imgproc::ImageBuffer> buffers;
  buffers.reserve(files.size());
  for (const fs::path& path : files) {
    cv::Mat gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
      std::cerr << "Warning: failed to load image " << path << "\n";
      continue;
    }
    if (!gray.isContinuous()) {
      gray = gray.clone();
    }
    imgproc::ImageBuffer buf;
    buf.filename = path.filename().string();
    buf.width = gray.cols;
    buf.height = gray.rows;
    buf.pixels.assign(gray.data, gray.data + gray.total());
    buffers.push_back(std::move(buf));
  }
  return buffers;
}

void SaveImageOutputs(const imgproc::ImageBuffer& input,
                      const std::vector<uint8_t>& filtered_pixels,
                      const std::string& output_dir,
                      const std::string& filter_name,
                      bool save_comparisons) {
  const cv::Mat src_mat(input.height, input.width, CV_8UC1,
                        const_cast<uint8_t*>(input.pixels.data()));
  const cv::Mat dst_mat(input.height, input.width, CV_8UC1,
                        const_cast<uint8_t*>(filtered_pixels.data()));

  const fs::path stem = fs::path(input.filename).stem();
  const fs::path out_file =
      fs::path(output_dir) / (stem.string() + "_" + filter_name + ".png");
  cv::imwrite(out_file.string(), dst_mat);

  if (save_comparisons) {
    cv::Mat diff_mat;
    cv::absdiff(src_mat, dst_mat, diff_mat);
    diff_mat *= 4;  // Amplify differences visually.

    cv::Mat combined;
    std::vector<cv::Mat> panels = {src_mat, dst_mat, diff_mat};
    cv::hconcat(panels, combined);

    // Downscale wide comparison strips so outputs stay compact.
    if (combined.cols > 2400) {
      const double scale = 2400.0 / static_cast<double>(combined.cols);
      cv::resize(combined, combined, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    const fs::path cmp_file =
        fs::path(output_dir) /
        ("compare_" + stem.string() + "_" + filter_name + ".png");
    cv::imwrite(cmp_file.string(), combined);
  }
}

void WritePerImageCsv(const std::string& csv_path,
                      const std::vector<imgproc::ImageTimingRow>& rows) {
  fs::create_directories(fs::path(csv_path).parent_path());
  std::ofstream ofs(csv_path);
  ofs << "filename,width,height,total_pixels,cpu_ms,naive_ms,tiled_ms,"
         "streams_ms,npp_ms,speedup_naive,speedup_tiled,speedup_streams,"
         "speedup_npp,naive_mae,tiled_mae,streams_mae,npp_mae\n";
  ofs << std::fixed << std::setprecision(4);
  for (const auto& r : rows) {
    const double s_naive = r.naive_ms > 0.0 ? r.cpu_ms / r.naive_ms : 0.0;
    const double s_tiled = r.tiled_ms > 0.0 ? r.cpu_ms / r.tiled_ms : 0.0;
    const double s_streams = r.streams_ms > 0.0 ? r.cpu_ms / r.streams_ms : 0.0;
    const double s_npp = r.npp_ms > 0.0 ? r.cpu_ms / r.npp_ms : 0.0;
    ofs << r.filename << "," << r.width << "," << r.height << ","
        << r.total_pixels << "," << r.cpu_ms << "," << r.naive_ms << ","
        << r.tiled_ms << "," << r.streams_ms << "," << r.npp_ms << ","
        << s_naive << "," << s_tiled << "," << s_streams << "," << s_npp
        << "," << r.naive_mae << "," << r.tiled_mae << "," << r.streams_mae
        << "," << r.npp_mae << "\n";
  }
}

void WriteSummaryCsv(const std::string& summary_path,
                     const imgproc::PipelineConfig& config,
                     const imgproc::FilterKernelSpec& kernel,
                     const imgproc::DeviceSummary& dev,
                     int image_count,
                     int64_t total_pixels,
                     double total_cpu_ms,
                     double total_naive_ms,
                     double total_tiled_ms,
                     double batch_streams_ms,
                     double total_npp_ms,
                     double avg_tiled_mae,
                     double avg_npp_mae) {
  fs::create_directories(fs::path(summary_path).parent_path());
  std::ofstream ofs(summary_path);
  ofs << "gpu_device,compute_capability,sm_count,vram_mb,filter,num_images,"
         "total_megapixels,num_streams,total_cpu_ms,total_naive_ms,"
         "total_tiled_ms,batch_streams_ms,total_npp_ms,speedup_tiled_vs_cpu,"
         "speedup_streams_vs_cpu,speedup_npp_vs_cpu,streams_mpix_per_sec,"
         "avg_tiled_mae,avg_npp_mae\n";
  const double total_mpix = static_cast<double>(total_pixels) / 1.0e6;
  const double speedup_tiled =
      total_tiled_ms > 0.0 ? total_cpu_ms / total_tiled_ms : 0.0;
  const double speedup_streams =
      batch_streams_ms > 0.0 ? total_cpu_ms / batch_streams_ms : 0.0;
  const double speedup_npp =
      total_npp_ms > 0.0 ? total_cpu_ms / total_npp_ms : 0.0;
  const double streams_mpix_s =
      batch_streams_ms > 0.0 ? total_mpix / (batch_streams_ms / 1000.0) : 0.0;

  ofs << std::fixed << std::setprecision(4) << "\"" << dev.device_name << "\","
      << dev.compute_major << "." << dev.compute_minor << ","
      << dev.multiprocessor_count << "," << dev.total_global_mem_mb << ","
      << kernel.name << "," << image_count << "," << total_mpix << ","
      << config.num_streams << "," << total_cpu_ms << "," << total_naive_ms
      << "," << total_tiled_ms << "," << batch_streams_ms << ","
      << total_npp_ms << "," << speedup_tiled << "," << speedup_streams << ","
      << speedup_npp << "," << streams_mpix_s << "," << avg_tiled_mae << ","
      << avg_npp_mae << "\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  imgproc::PipelineConfig config;
  if (!ParseArgs(argc, argv, &config)) {
    return 0;
  }

  const imgproc::FilterKernelSpec kernel =
      imgproc::GetFilterKernelSpec(config.filter);
  const imgproc::DeviceSummary dev = imgproc::QueryCudaDeviceSummary();

  std::cout << "============================================================\n";
  std::cout << "GPU Device        : " << dev.device_name << "\n";
  std::cout << "Compute Capability: " << dev.compute_major << "."
            << dev.compute_minor << " (" << dev.multiprocessor_count
            << " SMs, " << std::fixed << std::setprecision(0)
            << dev.total_global_mem_mb << " MB VRAM)\n";
  std::cout << "CUDA Runtime      : " << (dev.cuda_runtime_version / 1000)
            << "." << ((dev.cuda_runtime_version % 1000) / 10) << "\n";
  std::cout << "Filter Kernel     : " << kernel.name << " ("
            << kernel.kernel_size << "x" << kernel.kernel_size << ")\n";
  std::cout << "CUDA Streams      : " << config.num_streams << "\n";
  std::cout << "Timed Iterations  : " << config.iterations << "\n";
  std::cout << "============================================================\n";

  const std::vector<imgproc::ImageBuffer> inputs =
      LoadImagesFromDir(config.input_dir);
  if (inputs.empty()) {
    std::cerr << "No supported images found in " << config.input_dir << "\n";
    return 1;
  }

  fs::create_directories(config.output_dir);

  const bool run_cpu =
      config.mode == imgproc::ExecutionMode::kAll ||
      config.mode == imgproc::ExecutionMode::kCpu || config.verify;
  const bool run_naive = config.mode == imgproc::ExecutionMode::kAll ||
                         config.mode == imgproc::ExecutionMode::kNaive;
  const bool run_tiled = config.mode == imgproc::ExecutionMode::kAll ||
                         config.mode == imgproc::ExecutionMode::kTiled;
  const bool run_streams = config.mode == imgproc::ExecutionMode::kAll ||
                           config.mode == imgproc::ExecutionMode::kStreams;
  const bool run_npp = config.mode == imgproc::ExecutionMode::kAll ||
                       config.mode == imgproc::ExecutionMode::kNpp;

  const size_t n = inputs.size();
  std::vector<imgproc::ImageTimingRow> rows(n);
  std::vector<std::vector<uint8_t>> cpu_outputs(n);
  std::vector<std::vector<uint8_t>> primary_outputs(n);

  double total_cpu_ms = 0.0;
  double total_naive_ms = 0.0;
  double total_tiled_ms = 0.0;
  double total_npp_ms = 0.0;
  int64_t total_pixels = 0;

  for (size_t i = 0; i < n; ++i) {
    rows[i].filename = inputs[i].filename;
    rows[i].width = inputs[i].width;
    rows[i].height = inputs[i].height;
    rows[i].total_pixels =
        static_cast<int64_t>(inputs[i].width) * inputs[i].height;
    total_pixels += rows[i].total_pixels;

    if (run_cpu) {
      rows[i].cpu_ms = imgproc::RunCpuConvolution(
          inputs[i], kernel, config.iterations, &cpu_outputs[i]);
      total_cpu_ms += rows[i].cpu_ms;
      primary_outputs[i] = cpu_outputs[i];
    }

    if (run_naive) {
      std::vector<uint8_t> out;
      rows[i].naive_ms = imgproc::RunCudaNaiveConvolution(
          inputs[i], kernel, config.iterations, &out);
      total_naive_ms += rows[i].naive_ms;
      if (run_cpu) {
        rows[i].naive_mae =
            imgproc::ComputeMeanAbsoluteError(cpu_outputs[i], out);
      }
      primary_outputs[i] = std::move(out);
    }

    if (run_tiled) {
      std::vector<uint8_t> out;
      rows[i].tiled_ms = imgproc::RunCudaTiledConvolution(
          inputs[i], kernel, config.iterations, &out);
      total_tiled_ms += rows[i].tiled_ms;
      if (run_cpu) {
        rows[i].tiled_mae =
            imgproc::ComputeMeanAbsoluteError(cpu_outputs[i], out);
      }
      primary_outputs[i] = std::move(out);
    }

    if (run_npp) {
      std::vector<uint8_t> out;
      rows[i].npp_ms =
          imgproc::RunNppConvolution(inputs[i], kernel, config.iterations, &out);
      total_npp_ms += rows[i].npp_ms;
      if (run_cpu) {
        rows[i].npp_mae =
            imgproc::ComputeMeanAbsoluteError(cpu_outputs[i], out);
      }
      if (!run_tiled) {
        primary_outputs[i] = std::move(out);
      }
    }
  }

  double batch_streams_ms = 0.0;
  if (run_streams) {
    std::vector<std::vector<uint8_t>> stream_outputs;
    std::vector<double> per_image_stream_ms;
    batch_streams_ms = imgproc::RunCudaMultiStreamBatch(
        inputs, kernel, config.num_streams, config.iterations, &stream_outputs,
        &per_image_stream_ms);
    for (size_t i = 0; i < n; ++i) {
      rows[i].streams_ms = per_image_stream_ms[i];
      if (run_cpu) {
        rows[i].streams_mae =
            imgproc::ComputeMeanAbsoluteError(cpu_outputs[i], stream_outputs[i]);
      }
      primary_outputs[i] = std::move(stream_outputs[i]);
    }
  }

  for (size_t i = 0; i < n; ++i) {
    SaveImageOutputs(inputs[i], primary_outputs[i], config.output_dir,
                     kernel.name, config.save_comparisons);
  }

  WritePerImageCsv(config.csv_path, rows);

  double avg_tiled_mae = 0.0;
  double avg_npp_mae = 0.0;
  for (const auto& r : rows) {
    avg_tiled_mae += r.tiled_mae;
    avg_npp_mae += r.npp_mae;
  }
  avg_tiled_mae /= static_cast<double>(n);
  avg_npp_mae /= static_cast<double>(n);

  WriteSummaryCsv(config.summary_csv_path, config, kernel, dev,
                  static_cast<int>(n), total_pixels, total_cpu_ms,
                  total_naive_ms, total_tiled_ms, batch_streams_ms,
                  total_npp_ms, avg_tiled_mae, avg_npp_mae);

  std::cout << "\nPer-Image Benchmark Results (" << n << " images, "
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(total_pixels) / 1.0e6) << " MPixels total):\n";
  std::cout << std::left << std::setw(34) << "Image" << std::right
            << std::setw(11) << "Size" << std::setw(10) << "CPU(ms)"
            << std::setw(10) << "Naive" << std::setw(10) << "Tiled"
            << std::setw(10) << "Streams" << std::setw(10) << "NPP"
            << std::setw(10) << "Speedup\n";
  std::cout << std::string(105, '-') << "\n";

  for (const auto& r : rows) {
    const std::string dims =
        std::to_string(r.width) + "x" + std::to_string(r.height);
    const double best_gpu =
        r.streams_ms > 0.0
            ? r.streams_ms
            : (r.tiled_ms > 0.0 ? r.tiled_ms : r.npp_ms);
    const double speedup = best_gpu > 0.0 ? r.cpu_ms / best_gpu : 0.0;
    std::cout << std::left << std::setw(34) << r.filename << std::right
              << std::setw(11) << dims << std::setw(10) << std::setprecision(2)
              << r.cpu_ms << std::setw(10) << r.naive_ms << std::setw(10)
              << r.tiled_ms << std::setw(10) << r.streams_ms << std::setw(10)
              << r.npp_ms << std::setw(9) << speedup << "x\n";
  }

  std::cout << std::string(105, '-') << "\n";
  std::cout << std::left << std::setw(45) << "TOTAL / BATCH WALL TIME (ms)"
            << std::right << std::setw(10) << total_cpu_ms << std::setw(10)
            << total_naive_ms << std::setw(10) << total_tiled_ms
            << std::setw(10) << batch_streams_ms << std::setw(10)
            << total_npp_ms << "\n";

  if (total_cpu_ms > 0.0) {
    std::cout << "\nSpeedup Summary vs Single-Threaded CPU:\n";
    if (total_naive_ms > 0.0) {
      std::cout << "  CUDA Naive (Global Mem) : " << (total_cpu_ms / total_naive_ms)
                << "x\n";
    }
    if (total_tiled_ms > 0.0) {
      std::cout << "  CUDA Tiled (Shared Mem) : " << (total_cpu_ms / total_tiled_ms)
                << "x\n";
    }
    if (batch_streams_ms > 0.0) {
      std::cout << "  CUDA Multi-Stream Batch : "
                << (total_cpu_ms / batch_streams_ms) << "x ("
                << (static_cast<double>(total_pixels) / 1.0e6) /
                       (batch_streams_ms / 1000.0)
                << " MPixels/s)\n";
    }
    if (total_npp_ms > 0.0) {
      std::cout << "  NVIDIA NPP FilterBorder : " << (total_cpu_ms / total_npp_ms)
                << "x\n";
    }
  }
  if (run_cpu) {
    std::cout << "\nCorrectness Verification (Mean Absolute Error vs CPU):\n";
    std::cout << "  Avg Tiled MAE : " << std::setprecision(5) << avg_tiled_mae
              << " gray levels\n";
    std::cout << "  Avg NPP MAE   : " << std::setprecision(5) << avg_npp_mae
              << " gray levels\n";
  }
  return 0;
}
