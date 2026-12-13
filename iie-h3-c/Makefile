# Makefile for iie-h3-c (MiniMax-H3 33B Native C++/CUDA sm_121 Inference Engine)
CUDA_HOME    ?= /usr/local/cuda-13.0
NVCC         := $(CUDA_HOME)/bin/nvcc
CXX          := g++

PYTHON       ?= python3
VENV_SITE    ?= $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
CUTLASS_INC  := -I$(VENV_SITE)/flashinfer/data/cutlass/include -I$(VENV_SITE)/flashinfer/data/cutlass/tools/util/include
CUDNN_INC    := -I$(VENV_SITE)/nvidia/cudnn/include -I$(VENV_SITE)/include
CUDNN_LIB    := -L$(VENV_SITE)/nvidia/cudnn/lib
CUDNN_RPATH  := -Wl,-rpath,$(VENV_SITE)/nvidia/cudnn/lib

CUTE_LIB     := -L$(VENV_SITE)/nvidia_cutlass_dsl/cu12/lib
CUTE_RPATH   := -Wl,-rpath,$(VENV_SITE)/nvidia_cutlass_dsl/cu12/lib
AOT_DIR      := aot/build
AOT_OBJS     := $(AOT_DIR)/sol_attn_sm120_masked.o $(AOT_DIR)/sol_attn_sm120_unmasked.o

CUDA_INC     := -I$(CUDA_HOME)/include -Iinclude -Isrc -I$(AOT_DIR)
CUDA_LIB     := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/targets/sbsa-linux/lib
CUDA_RPATH   := -Wl,-rpath,$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/targets/sbsa-linux/lib -Wl,-rpath,\$$ORIGIN

CXXFLAGS     := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-unused-parameter $(CUDA_INC) $(CUDNN_INC)
NVCCFLAGS    := -arch=sm_121 -O3 -std=c++17 -Xcompiler -fPIC -Iinclude -Isrc -I$(AOT_DIR)

NVCC_RPATHS  := -Xlinker -rpath -Xlinker $(CUDA_HOME)/lib64 \
                -Xlinker -rpath -Xlinker $(CUDA_HOME)/targets/sbsa-linux/lib \
                -Xlinker -rpath -Xlinker $(VENV_SITE)/nvidia/cudnn/lib \
                -Xlinker -rpath -Xlinker $(VENV_SITE)/nvidia_cutlass_dsl/cu12/lib \
                -Xlinker -rpath -Xlinker '$$ORIGIN'

BASE_LIBS    := -lcudart -lcuda -lnvrtc -lcublas -lcublasLt -l:libcudnn.so.9 -lcute_dsl_runtime -lpthread -lm
LDFLAGS      := $(CUDA_LIB) $(CUDNN_LIB) $(CUTE_LIB) $(CUDA_RPATH) $(CUDNN_RPATH) $(CUTE_RPATH) $(BASE_LIBS)

BUILD_DIR    := build

.PHONY: all clean phase1 phase2 phase3 phase4 phase6

all: phase1 phase2 phase3 phase4 phase6

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/iie_h3_kernels.o: src/iie_h3_kernels.cu src/iie_h3_kernels.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/iie_h3_sol_preprocess.o: src/iie_h3_sol_preprocess.cu src/iie_h3_sol_preprocess.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/iie_h3_solver.o: src/iie_h3_solver.cu src/iie_h3_solver.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/iie_h3_fc1_swiglu.o: src/iie_h3_fc1_swiglu.cu src/iie_h3_fc1_swiglu.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --expt-relaxed-constexpr -diag-suppress 20012 $(CUTLASS_INC) -c $< -o $@

$(BUILD_DIR)/iie_h3_cudnn_sdpa.o: src/iie_h3_cudnn_sdpa.cpp src/iie_h3_cudnn_sdpa.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/iie_h3_sol_attn.o: src/iie_h3_sol_attn.cpp src/iie_h3_sol_attn.h src/iie_h3_sol_preprocess.cuh | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_layer_parity: src/test_layer_parity.cu $(BUILD_DIR)/iie_h3_kernels.o $(BUILD_DIR)/iie_h3_cudnn_sdpa.o include/iie_h3_format.h src/iie_h3_loader.cuh src/iie_h3_cublaslt.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/test_layer_parity.cu $(BUILD_DIR)/iie_h3_kernels.o $(BUILD_DIR)/iie_h3_cudnn_sdpa.o -o $@ \
		$(CUDA_LIB) $(CUDNN_LIB) $(NVCC_RPATHS) -lcudart -lcuda -lnvrtc -lcublas -lcublasLt -l:libcudnn.so.9 -lpthread -lm

$(BUILD_DIR)/test_sol_attn_parity: src/test_sol_attn_parity.cu $(BUILD_DIR)/iie_h3_sol_attn.o $(BUILD_DIR)/iie_h3_sol_preprocess.o $(AOT_OBJS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/test_sol_attn_parity.cu $(BUILD_DIR)/iie_h3_sol_attn.o $(BUILD_DIR)/iie_h3_sol_preprocess.o $(AOT_OBJS) -o $@ \
		$(CUDA_LIB) $(CUDNN_LIB) $(CUTE_LIB) $(NVCC_RPATHS) $(BASE_LIBS)

$(BUILD_DIR)/bench_phase3_ab: src/bench_phase3_ab.cu $(BUILD_DIR)/iie_h3_kernels.o $(BUILD_DIR)/iie_h3_sol_preprocess.o $(BUILD_DIR)/iie_h3_fc1_swiglu.o include/iie_h3_format.h src/iie_h3_loader.cuh src/iie_h3_cublaslt.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/bench_phase3_ab.cu $(BUILD_DIR)/iie_h3_kernels.o $(BUILD_DIR)/iie_h3_sol_preprocess.o $(BUILD_DIR)/iie_h3_fc1_swiglu.o -o $@ \
		$(CUDA_LIB) $(NVCC_RPATHS) -lcudart -lcuda -lcublas -lcublasLt -lpthread -lm

$(BUILD_DIR)/gb10_ceilings: tools/gb10_ceilings.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcublasLt -lcublas

$(BUILD_DIR)/iie_h3_engine.o: src/iie_h3_engine.cu include/iie_h3_api.h include/iie_h3_format.h src/iie_h3_loader.cuh src/iie_h3_cublaslt.cuh src/iie_h3_kernels.cuh src/iie_h3_sol_preprocess.cuh src/iie_h3_sol_attn.h src/iie_h3_cudnn_sdpa.h src/iie_h3_fc1_swiglu.h src/iie_h3_solver.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

ENGINE_OBJS := $(BUILD_DIR)/iie_h3_engine.o \
               $(BUILD_DIR)/iie_h3_kernels.o \
               $(BUILD_DIR)/iie_h3_sol_preprocess.o \
               $(BUILD_DIR)/iie_h3_sol_attn.o \
               $(BUILD_DIR)/iie_h3_cudnn_sdpa.o \
               $(BUILD_DIR)/iie_h3_fc1_swiglu.o \
               $(BUILD_DIR)/iie_h3_solver.o \
               $(AOT_OBJS)

$(BUILD_DIR)/libiie_h3_c.so: $(ENGINE_OBJS) | $(BUILD_DIR)
	$(CXX) -shared -fPIC $(ENGINE_OBJS) -o $@ $(LDFLAGS)

$(BUILD_DIR)/openvdn_kernels.o: openvdn/openvdn_kernels.cu openvdn/openvdn_kernels.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Iopenvdn -c $< -o $@

$(BUILD_DIR)/openvdn_window_sdpa.o: openvdn/openvdn_window_sdpa.cpp openvdn/openvdn_window_sdpa.h openvdn/openvdn_kernels.cuh | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iopenvdn -c $< -o $@

$(BUILD_DIR)/iie_h3_openvdn_api.o: openvdn/iie_h3_openvdn_api.cpp openvdn/openvdn_kernels.cuh openvdn/openvdn_window_sdpa.h src/iie_h3_fc1_swiglu.h src/iie_h3_kernels.cuh | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iopenvdn -c $< -o $@

OPENVDN_OBJS := $(BUILD_DIR)/openvdn_kernels.o \
                $(BUILD_DIR)/openvdn_window_sdpa.o \
                $(BUILD_DIR)/iie_h3_openvdn_api.o \
                $(BUILD_DIR)/iie_h3_fc1_swiglu.o \
                $(BUILD_DIR)/iie_h3_kernels.o

$(BUILD_DIR)/libiie_h3_openvdn.so: $(OPENVDN_OBJS) | $(BUILD_DIR)
	$(CXX) -shared -fPIC $(OPENVDN_OBJS) -o $@ $(CUDA_LIB) $(CUDNN_LIB) $(CUDA_RPATH) $(CUDNN_RPATH) -lcudart -lcuda -lnvrtc -lcublas -lcublasLt -l:libcudnn.so.9 -lpthread -lm

phase1: $(BUILD_DIR)/test_layer_parity $(BUILD_DIR)/gb10_ceilings
phase2: $(BUILD_DIR)/test_sol_attn_parity
phase3: $(BUILD_DIR)/bench_phase3_ab
phase4: $(BUILD_DIR)/libiie_h3_c.so
phase6: $(BUILD_DIR)/libiie_h3_openvdn.so

clean:
	rm -rf $(BUILD_DIR)
