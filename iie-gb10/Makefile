# Makefile for iie-gb10 (Iternal Inference Engine on NVIDIA Dell GB10, sm_121, CUDA 13.0)
CUDA_HOME ?= /usr/local/cuda-13.0
NVCC      := $(CUDA_HOME)/bin/nvcc
CC        := gcc
CXX       := g++

CUDA_INC  := -I$(CUDA_HOME)/include -Iinclude -Isrc
CUDA_LIB  := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/targets/sbsa-linux/lib
RPATH     := -Wl,-rpath,$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/targets/sbsa-linux/lib -Wl,-rpath,\$$ORIGIN

CFLAGS    := -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -fPIC -Iinclude -Isrc
NVCCFLAGS := -arch=sm_121 -O3 -Xcompiler -fPIC -Iinclude -Isrc --use_fast_math
LDFLAGS   := $(CUDA_LIB) $(RPATH) -lcudart -lcublas -lcublasLt -lpthread -lm

BUILD_DIR := build

LIB_OBJS  := $(BUILD_DIR)/tokenizer.o \
             $(BUILD_DIR)/engram_nvme.o \
             $(BUILD_DIR)/gpu_cuda.o \
             $(BUILD_DIR)/model_gb10.o \
             $(BUILD_DIR)/iie_api.o

TARGETS   := $(BUILD_DIR)/libiie_gb10.so \
             $(BUILD_DIR)/iie-gb10 \
             $(BUILD_DIR)/iie-gb10-server \
             $(BUILD_DIR)/test_cuda_kernels

.PHONY: all clean test

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c include/iie_format.h include/iie_api.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_cuda.o: src/gpu_cuda.cu src/gpu_cuda.h include/iie_format.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/libiie_gb10.so: $(LIB_OBJS)
	$(CXX) -shared -fPIC $(LIB_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/iie-gb10: src/main.c $(BUILD_DIR)/libiie_gb10.so
	$(CC) $(CFLAGS) src/main.c -L$(BUILD_DIR) -liie_gb10 -Wl,-rpath,\$$ORIGIN -lm -o $@

$(BUILD_DIR)/iie-gb10-server: src/server.c $(BUILD_DIR)/libiie_gb10.so
	$(CC) $(CFLAGS) src/server.c -L$(BUILD_DIR) -liie_gb10 -Wl,-rpath,\$$ORIGIN -lm -o $@

$(BUILD_DIR)/test_cuda_kernels: src/test_cuda_kernels.cu $(BUILD_DIR)/gpu_cuda.o $(BUILD_DIR)/engram_nvme.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/model_gb10.o
	$(NVCC) -arch=sm_121 -O3 -Iinclude -Isrc src/test_cuda_kernels.cu \
	    $(BUILD_DIR)/gpu_cuda.o $(BUILD_DIR)/engram_nvme.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/model_gb10.o \
	    -o $@ $(CUDA_LIB) -lcudart -lcublas -lcublasLt -lpthread -lm \
	    -Xlinker -rpath -Xlinker $(CUDA_HOME)/lib64 -Xlinker -rpath -Xlinker $(CUDA_HOME)/targets/sbsa-linux/lib

test: $(BUILD_DIR)/test_cuda_kernels
	./$(BUILD_DIR)/test_cuda_kernels

clean:
	rm -rf $(BUILD_DIR)
