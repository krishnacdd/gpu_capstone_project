# Capstone Project Description

## Purpose & Motivation
Image convolution is a foundational building block for computer vision, medical imaging, autonomous perception, and real-time video filtering. While single-threaded CPU implementations scale linearly with pixel count and kernel area $O(W \cdot H \cdot K^2)$, modern GPUs can exploit massive data-level parallelism across millions of pixels simultaneously—provided memory bandwidth and PCIe host-device transfer overheads are carefully managed.

The goal of this capstone project was to build an end-to-end, production-style **CUDA C++ batch image processing pipeline** that processes batches of multi-resolution images (`1024x1024`, `1280x720`, `1920x1080`, and `2048x2048`, totaling **32.95 megapixels** across 16 images) and systematically quantifies the performance progression from a CPU baseline through naive CUDA, shared-memory tiled CUDA, NVIDIA NPP, and multi-stream asynchronous batch execution.

---

## Algorithms & GPU Kernels Implemented

1. **Single-Threaded CPU Reference (`src/cpu_reference.cc`)**
   - Implements exact 2D spatial convolution with clamped (replicated) boundary handling and `std::lround` clamping to `[0, 255]`.
   - Serves both as the performance baseline and ground-truth numerical oracle (`MAE` verification).

2. **Naive Global-Memory Kernel (`NaiveConvolve2DKernel` in `src/cuda_kernels.cu`)**
   - Maps each GPU thread `(x, y)` in a `16x16` thread block to one output pixel.
   - Reads all $K^2$ neighborhood pixels and filter weights directly from global memory, demonstrating high global memory traffic.

3. **Tiled Shared-Memory + Constant-Memory Kernel (`TiledConvolve2DKernel`)**
   - Stores filter coefficients in `__constant__ float d_const_kernel[25]`, allowing single-cycle warp-uniform broadcast.
   - Uses a `16x16` thread block to collaboratively load a `(16 + 2R) x (16 + 2R)` tile (including halo apron pixels) into fast on-chip `__shared__` memory before `__syncthreads()`, dramatically reducing redundant global memory reads.

4. **Multi-Stream Pinned-Memory Batch Engine (`RunCudaMultiStreamBatch`)**
   - Allocates page-locked host staging buffers (`cudaMallocHost`) and per-stream device buffers across `N = 4` `cudaStream_t` instances.
   - Dispatches `cudaMemcpyAsync` (H2D) $\rightarrow$ `TiledConvolve2DKernel` $\rightarrow$ `cudaMemcpyAsync` (D2H) round-robin across streams so PCIe DMA transfers overlap with SM compute.

5. **NVIDIA Performance Primitives Pipeline (`RunNppConvolution` in `src/npp_pipeline.cc`)**
   - Integrates `nppiFilterBorder32f_8u_C1R_Ctx` with `NppStreamContext` and `NPP_BORDER_REPLICATE` to benchmark our hand-written CUDA kernels against NVIDIA's vendor-tuned library.

---

## Key Challenges & How They Were Solved

1. **Toolchain ABI Mismatch (`nvcc` vs `g++-15` + OpenCV 4.10)**
   - **Challenge:** Linking `.o` files compiled with `g++` 15 against system OpenCV 4.10 using `nvcc` failed with `undefined reference to __cxa_call_terminate@CXXABI_1.3.15` because `nvcc` invokes an older host linker configuration.
   - **Solution:** Separated compilation (`nvcc` for `.cu` kernels, `g++` for `.cc` host files) and performed final linking with `g++` against `-lcudart`, `-lnpp*`, and OpenCV libraries.

2. **PCIe Transfer Bottleneck Dominating Kernel Compute**
   - **Challenge:** On an RTX 4050 Laptop GPU, once the 5×5 convolution kernel was optimized using shared memory, single-image execution time (`13.65 ms` across 16 images) was heavily bound by synchronous `cudaMemcpy` H2D/D2H transfers rather than arithmetic compute.
   - **Solution:** Implemented `RunCudaMultiStreamBatch` with pinned host memory (`cudaMallocHost`) and 4 concurrent CUDA streams, overlapping PCIe transfers with kernel execution and cutting total batch wall time from `13.65 ms` down to **`6.37 ms`** (**244.04×** speedup over CPU, **5.17 GPixels/s**).

3. **Boundary & Rounding Consistency Across CPU, CUDA, and NPP**
   - **Challenge:** Verifying exact pixel-level accuracy across five backends required matching border replication and floating-point rounding.
   - **Solution:** Implemented uniform `ClampCoord` border replication and `rintf()` rounding in CUDA, achieving **`0.00000` Mean Absolute Error (MAE)** vs CPU across all 16 images, while documenting the expected `0.44121` MAE on 5×5 Gaussian in NPP due to NPP's internal fixed-point scaling.

---

## Results & Lessons Learned

- **Results (32.95 MPixels across 16 images on RTX 4050):**
  - **5×5 Gaussian:** CPU `1555.46 ms` $\rightarrow$ CUDA Naive `15.35 ms` (`101.4×`) $\rightarrow$ CUDA Tiled `13.65 ms` (`114.0×`) $\rightarrow$ NVIDIA NPP `11.88 ms` (`131.0×`) $\rightarrow$ **CUDA 4-Stream Batch `6.37 ms` (`244.04×`, `5,170.00 MPixels/s`)**.
  - **3×3 Laplacian:** CPU `654.54 ms` $\rightarrow$ **CUDA 4-Stream Batch `4.43 ms` (`147.70×`, `7,435.62 MPixels/s`)** with `0.00000` MAE across every backend.
- **Lessons Learned:**
  1. **Memory bandwidth & PCIe transfers dominate low-to-moderate arithmetic-intensity kernels:** On 3×3 kernels, Naive and Tiled kernels perform similarly (`10.96 ms` vs `10.70 ms`) because L1/L2 caches already absorb small halos, whereas 5×5 kernels show clear shared-memory gains (`15.35 ms` vs `13.65 ms`).
  2. **Streams + pinned memory deliver the largest batch-level leap:** Overlapping H2D, kernel, and D2H across 4 streams more than doubled effective throughput over sequential single-stream GPU execution (`13.65 ms` $\rightarrow$ `6.37 ms`).
  3. **Always benchmark against vendor libraries (NPP) and verify against a CPU oracle:** Having automated MAE checks and CSV logging built into the CLI immediately catches subtle off-by-one border or rounding discrepancies.
