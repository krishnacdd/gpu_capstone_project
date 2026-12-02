# Copyright 2026 CUDA Batch Image Processing Capstone Project.
# Makefile for building and running the CUDA Batch Image Processing Pipeline.

NVCC := nvcc
CXX := g++
TARGET := bin/cuda_batch_imgproc
GEN_TARGET := bin/generate_test_images

# Detect GPU compute capability if needed, default to sm_89
# (NVIDIA GeForce RTX 4050 Laptop GPU - Ada Lovelace).
GPU_ARCH ?= sm_89

OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
OPENCV_LIBS := $(shell pkg-config --libs opencv4)

INCLUDES := -Iinclude $(OPENCV_CFLAGS)
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra
NVCCFLAGS := -std=c++17 -O3 -arch=$(GPU_ARCH) -Xcompiler "-Wall -Wextra"
LDFLAGS := -lcudart -lnppc -lnppif -lnppidei -lnppisu $(OPENCV_LIBS)

CPP_SRCS := src/main.cc src/cpu_reference.cc src/npp_pipeline.cc
CU_SRCS := src/cuda_kernels.cu

CPP_OBJS := $(patsubst src/%.cc,bin/%.o,$(CPP_SRCS))
CU_OBJS := $(patsubst src/%.cu,bin/%.o,$(CU_SRCS))
OBJS := $(CPP_OBJS) $(CU_OBJS)

.PHONY: all build generate-data run clean help

all: build

build: $(TARGET) $(GEN_TARGET)

$(TARGET): $(OBJS) | bin
	$(CXX) $(CXXFLAGS) $(OBJS) -o $@ $(LDFLAGS)

$(GEN_TARGET): bin/generate_test_images.o | bin
	$(CXX) $(CXXFLAGS) $< -o $@ $(OPENCV_LIBS)

bin/%.o: src/%.cc | bin
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

bin/%.o: src/%.cu | bin
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

bin:
	mkdir -p bin

generate-data: $(GEN_TARGET)
	./$(GEN_TARGET) --output-dir data/input --count 16

run: build
	./$(TARGET) --input-dir data/input --output-dir data/output \
		--csv results/benchmark_metrics.csv \
		--summary-csv results/summary_report.csv \
		--filter gaussian --mode all --streams 4 --verify --save-comparisons

clean:
	rm -rf bin/*.o $(TARGET) $(GEN_TARGET)

help:
	@echo "Available targets:"
	@echo "  make build          - Compile the CUDA + NPP + OpenCV binary"
	@echo "  make generate-data  - Generate 16 multi-resolution test images"
	@echo "  make run            - Run the full batch benchmark pipeline"
	@echo "  make clean          - Remove compiled object files and binary"
