CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
CXX  := $(shell command -v g++-14 >/dev/null 2>&1 && echo g++-14 || echo g++)
CC   := $(shell command -v gcc-14 >/dev/null 2>&1 && echo gcc-14 || echo gcc)
AR   := ar

BUILD_DIR := build
CXXFLAGS := -O3 -std=c++20 -fPIC -march=native -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mavx512bf16 -mavx512vnni -Wall -Wextra
CFLAGS   := -O3 -std=c11 -fPIC -Wall -Wextra
NVCCFLAGS := -O3 -std=c++17 -ccbin $(CXX) -gencode arch=compute_120a,code=sm_120a --allow-unsupported-compiler --compiler-options "-fPIC -O3 -march=native"

all: $(BUILD_DIR)/libktv_cpu_zen5.a $(BUILD_DIR)/libktv_io_engram.a $(BUILD_DIR)/libktv_cuda_sm120.a

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/ktv_cpu_zen5.o: cpu_zen5/ktv_cpu_zen5.cpp cpu_zen5/ktv_cpu_zen5.hpp common/ktv_mailbox.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_image_codec.o: common/ktv_image_codec.cpp common/ktv_image_codec.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/libktv_cpu_zen5.a: $(BUILD_DIR)/ktv_cpu_zen5.o $(BUILD_DIR)/ktv_image_codec.o
	$(AR) rcs $@ $^

$(BUILD_DIR)/ktv_io_engram.o: io_engram/ktv_io_engram.c io_engram/ktv_io_engram.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/libktv_io_engram.a: $(BUILD_DIR)/ktv_io_engram.o
	$(AR) rcs $@ $^

$(BUILD_DIR)/ktv_cuda_sm120.o: cuda_sm120/ktv_cuda_sm120.cu cuda_sm120/ktv_cuda_sm120.hpp cuda_sm120/ktv_pdl.cuh common/ktv_mailbox.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_p2p_sm120.o: cuda_sm120/ktv_p2p_sm120.cu cuda_sm120/ktv_p2p_sm120.hpp cuda_sm120/ktv_pdl.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_moe_p0_sm120.o: cuda_sm120/ktv_moe_p0_sm120.cu cuda_sm120/ktv_moe_p0_sm120.hpp cuda_sm120/ktv_pdl.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_ops_sm120.o: cuda_sm120/ktv_ops_sm120.cu cuda_sm120/ktv_ops_sm120.hpp common/ktv_mailbox.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_lora_sm120.o: cuda_sm120/ktv_lora_sm120.cu cuda_sm120/ktv_lora_sm120.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/ktv_runtime_sm120.o: cuda_sm120/ktv_runtime_sm120.cu cuda_sm120/ktv_runtime_sm120.hpp cpu_zen5/ktv_cpu_zen5.hpp common/ktv_mailbox.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/libktv_cuda_sm120.a: $(BUILD_DIR)/ktv_cuda_sm120.o $(BUILD_DIR)/ktv_p2p_sm120.o $(BUILD_DIR)/ktv_moe_p0_sm120.o $(BUILD_DIR)/ktv_ops_sm120.o $(BUILD_DIR)/ktv_lora_sm120.o $(BUILD_DIR)/ktv_runtime_sm120.o
	$(AR) rcs $@ $^

clean:
	rm -rf $(BUILD_DIR)
