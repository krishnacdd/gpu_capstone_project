# CUDA Batch Image Processing & Multi-Stream Convolution Pipeline

A GPU-accelerated batch 2D image convolution and edge-detection pipeline built with **CUDA C++17**, **NVIDIA Performance Primitives (NPP)**, and **OpenCV 4**, following the **Google C++ Style Guide** and the Coursera *CUDA at Scale for the Enterprise* capstone template.

In a single execution, the tool processes a multi-resolution batch of images (`1024x1024`, `1280x720`, `1920x1080`, `2048x2048` — **32.95 MPixels across 16 images**) and benchmarks **five execution backends**:
1. **Single-Threaded CPU Reference** (`src/cpu_reference.cc`)
2. **CUDA Naive Global-Memory Kernel** (`NaiveConvolve2DKernel`)
3. **CUDA Tiled Shared-Memory + Constant-Memory Kernel** (`TiledConvolve2DKernel`)
4. **CUDA Multi-Stream Async + Pinned-Memory Batch Pipeline** (`RunCudaMultiStreamBatch`)
5. **NVIDIA NPP Stream-Aware Filter** (`nppiFilterBorder32f_8u_C1R_Ctx`)

---

## Hardware & Environment Used

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, Compute Capability `8.9`, 20 SMs, 5,822 MB VRAM)
- **CUDA Toolkit:** CUDA `12.4` (`nvcc 12.4.131`)
- **Libraries:** NVIDIA Performance Primitives (`libnppc`, `libnppif`, `libnppidei`, `libnppisu`), OpenCV `4.10` (`libopencv-dev`)
- **Compiler:** `g++ 15.2.0` (`-std=c++17 -O3 -Wall -Wextra`)

### Installing Dependencies (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y build-essential nvidia-cuda-toolkit libopencv-dev pkg-config
```

---

## Repository Structure

```text
.
├── Makefile                      # Builds bin/cuda_batch_imgproc and bin/generate_test_images
├── run.sh                        # One-command build, dataset check, run, and logging script
├── README.md                     # Build, CLI usage, architecture, and benchmark summary
├── PROJECT_DESCRIPTION.md        # Detailed capstone description (algorithms, challenges, lessons)
├── include/
│   ├── common.h                  # Config structs, filter specs, CUDA_CHECK / NPP_CHECK macros
│   ├── cpu_reference.h           # CPU reference 2D convolution and MAE verification
│   ├── cuda_kernels.h            # Naive, Tiled Shared-Memory, and Multi-Stream CUDA runners
│   └── npp_pipeline.h            # Stream-aware NVIDIA NPP convolution runner
├── src/
│   ├── main.cc                   # CLI parser, OpenCV batch I/O, CSV/comparison image writer
│   ├── cpu_reference.cc          # Host reference implementation and MAE calculation
│   ├── cuda_kernels.cu           # Custom CUDA kernels and pinned-memory multi-stream engine
│   ├── npp_pipeline.cc           # NPP nppiFilterBorder32f_8u_C1R_Ctx pipeline
│   └── generate_test_images.cc   # Deterministic multi-resolution synthetic image generator
├── data/
│   ├── input/                    # 16 generated PNG images (1024x1024 to 2048x2048)
│   └── output/                   # Filtered PNG outputs + side-by-side comparison strips
└── results/
    ├── benchmark_metrics.csv     # Per-image timings, speedups, and MAE (5x5 Gaussian)
    ├── summary_report.csv        # Aggregate batch metrics (5x5 Gaussian)
    ├── execution.log             # Full CLI execution transcript (5x5 Gaussian)
    ├── laplacian_metrics.csv     # Per-image timings and MAE (3x3 Laplacian)
    ├── laplacian_summary.csv     # Aggregate batch metrics (3x3 Laplacian)
    └── laplacian_execution.log   # Full CLI execution transcript (3x3 Laplacian)
```

---

## Building & Running

### Quick Start (Recommended)
```bash
./run.sh gaussian all 4
```
This automatically builds both binaries, generates the 16 test images in `data/input/` if missing, runs all 5 execution backends across all 16 images using 4 CUDA streams, saves filtered images and comparison strips to `data/output/`, and writes CSVs + logs to `results/`.

### Manual Build & CLI Usage
```bash
make build
make generate-data   # Generates 16 multi-resolution test PNGs in data/input/

./bin/cuda_batch_imgproc \
  --input-dir data/input \
  --output-dir data/output \
  --csv results/benchmark_metrics.csv \
  --summary-csv results/summary_report.csv \
  --filter gaussian \
  --mode all \
  --streams 4 \
  --iterations 3 \
  --verify \
  --save-comparisons
```

### CLI Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input-dir DIR` | `data/input` | Directory of input images (`.png`, `.jpg`, `.bmp`, `.tif`) |
| `--output-dir DIR` | `data/output` | Output directory for filtered images |
| `--csv PATH` | `results/benchmark_metrics.csv` | Per-image CSV output path |
| `--summary-csv PATH` | `results/summary_report.csv` | Batch summary CSV output path |
| `--filter NAME` | `gaussian` | Convolution filter: `gaussian`, `box`, `sharpen`, `laplacian` |
| `--mode NAME` | `all` | Backend mode: `all`, `cpu`, `naive`, `tiled`, `streams`, `npp` |
| `--streams N` | `4` | Number of concurrent CUDA streams for batch mode |
| `--iterations N` | `3` | Timed iterations per image/batch (after warm-up) |
| `--verify` / `--no-verify` | `--verify` | Verify GPU outputs against CPU via Mean Absolute Error |
| `--save-comparisons` / `--no-comparisons` | `--save-comparisons` | Save side-by-side `Original \| Filtered \| 4x Diff` strips |
| `-h`, `--help` | — | Show CLI help message |

---

## Measured Benchmark Results (RTX 4050, CUDA 12.4)

### 1. 5×5 Gaussian Smoothing (`16` images, `32.95 MPixels`, `4` streams)
| Backend | Batch Total Time (ms) | Speedup vs CPU | Throughput (MPixels/s) | Avg MAE vs CPU |
| :--- | ---: | ---: | ---: | ---: |
| CPU Reference (Single-Threaded) | 1,555.46 | 1.00× | 21.18 | — |
| CUDA Naive (Global Memory) | 15.35 | 101.36× | 2,146.73 | 0.00000 |
| CUDA Tiled (`__shared__` + `__constant__`) | 13.65 | 113.98× | 2,414.09 | 0.00000 |
| NVIDIA NPP (`nppiFilterBorder32f_8u_C1R_Ctx`) | 11.88 | 130.99× | 2,773.76 | 0.44121 |
| **CUDA Multi-Stream Batch (Pinned + 4 Streams)** | **6.37** | **244.04×** | **5,170.00** | **0.00000** |

### 2. 3×3 Laplacian Edge Detection (`16` images, `32.95 MPixels`, `4` streams)
| Backend | Batch Total Time (ms) | Speedup vs CPU | Throughput (MPixels/s) | Avg MAE vs CPU |
| :--- | ---: | ---: | ---: | ---: |
| CPU Reference (Single-Threaded) | 654.54 | 1.00× | 50.34 | — |
| CUDA Naive (Global Memory) | 10.96 | 59.73× | 3,006.60 | 0.00000 |
| CUDA Tiled (`__shared__` + `__constant__`) | 10.70 | 61.20× | 3,079.65 | 0.00000 |
| NVIDIA NPP (`nppiFilterBorder32f_8u_C1R_Ctx`) | 9.60 | 68.16× | 3,432.53 | 0.00000 |
| **CUDA Multi-Stream Batch (Pinned + 4 Streams)** | **4.43** | **147.70×** | **7,435.62** | **0.00000** |

---

## Key GPU Engineering Highlights

1. **Memory Hierarchy Optimization:** `TiledConvolve2DKernel` loads `(16 + 2R) x (16 + 2R)` tiles into `__shared__` memory with halo aprons and broadcasts filter coefficients from `__constant__` memory (`d_const_kernel`), reducing redundant global DRAM accesses by up to `25x` for 5×5 kernels.
2. **Asynchronous Overlapping with CUDA Streams & Pinned Memory:** Single-image GPU runs are dominated by PCIe host-to-device and device-to-host transfer latency. `RunCudaMultiStreamBatch` stages batches in page-locked memory (`cudaMallocHost`) and dispatches work across `N` `cudaStream_t` queues so DMA copies overlap concurrently with kernel execution, raising throughput from **2.41 GPixels/s** (sequential tiled) to **5.17 GPixels/s** (4-stream batch).
3. **Library Benchmarking & Numerical Verification:** Comparing custom CUDA kernels directly against `nppiFilterBorder32f_8u_C1R_Ctx` and a CPU reference reveals exact rounding behavior (`0.00000` MAE for our custom CUDA kernels using `rintf()`, vs `0.44121` MAE for NPP on 5×5 Gaussian due to internal fixed-point accumulation).
