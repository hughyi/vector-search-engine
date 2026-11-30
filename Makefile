# Makefile -- Distributed GPU vector search engine (CSCI 596)
#
#   make test      build and run the CPU correctness tests (no GPU needed)
#   make tests     build the CPU tests without running them
#   make test-gpu  build and run the single-GPU tests (needs nvcc and a GPU);
#                  includes SIFT1M recall when $(SIFT_DIR)/base.fbin exists
#   make gpu-tests build the GPU tests without running them
#   make hello     MPI + OpenMP + CUDA + cuBLAS toolchain check (needs nvcc, MPI)
#   make vsearch   the distributed engine, bin/vsearch (needs nvcc and MPI)
#   make vsearch-cpu  the same engine without CUDA (--backend cpu only), for laptops
#   make e1        E1 experiments (not written yet)
#   make clean
#
# Discovery:  module purge; module load usc; module load cuda; make test
# macOS (no CUDA; Apple clang has no -fopenmp):  make test CXX=g++-16
#
# All settings below can be overridden on the command line, e.g. make ARCH=sm_86.

# GPU architecture: A100 = sm_80, A40 = sm_86, L40S = sm_89
ARCH      ?= sm_80
NVCC      ?= nvcc
PYTHON    ?= python3

CXXSTD    := -std=c++17
CXXFLAGS  ?= -O3 -Wall -Wextra
OMPFLAGS  := -fopenmp
# -ccbin: nvcc compiles host code with the same compiler as the .cpp objects,
# so the C++ runtime and libgomp match at link time.
NVCCFLAGS ?= -ccbin $(CXX) -O3 -arch=$(ARCH) $(CXXSTD) -Xcompiler -fopenmp,-Wall
CUDA_LIBS ?= -lcublas -lgomp

# MPI as in the course: -I${OPENMPI_ROOT}/include -L${OPENMPI_ROOT}/lib -lmpi.
# Falls back to asking mpicxx when OPENMPI_ROOT is not set (nvcc does not take
# mpicxx's full flag list, so only include dirs, lib dirs and libs are used).
MPI_ROOT  ?= $(OPENMPI_ROOT)
ifneq ($(strip $(MPI_ROOT)),)
MPI_INC   ?= -I$(MPI_ROOT)/include
MPI_LIB   ?= -L$(MPI_ROOT)/lib -lmpi
else
MPI_INC   ?= $(addprefix -I,$(shell mpicxx --showme:incdirs 2>/dev/null))
MPI_LIB   ?= $(addprefix -L,$(shell mpicxx --showme:libdirs 2>/dev/null)) \
             $(addprefix -l,$(shell mpicxx --showme:libs 2>/dev/null))
endif

BUILD := build
BIN   := bin
INC   := -Iinclude

# Host (CPU) sources shared by the engine and the tests.
HOST_SRCS := src/io.cpp src/cpu_ref.cpp src/options.cpp src/results_csv.cpp src/cpu_searcher.cpp
HOST_OBJS := $(HOST_SRCS:%.cpp=$(BUILD)/%.o)

TEST_SRCS := tests/test_io.cpp tests/test_cpu_ref.cpp tests/test_topk_merge.cpp \
             tests/test_options.cpp tests/test_results_csv.cpp
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BIN)/tests/%)

.PHONY: all tests test gpu-tests test-gpu hello vsearch vsearch-cpu e1 clean
.DEFAULT_GOAL := all

all: tests

# ---- host objects and CPU tests ----
$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXSTD) $(CXXFLAGS) $(OMPFLAGS) $(INC) -MMD -MP -c $< -o $@

$(BIN)/tests/%: $(BUILD)/tests/%.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# Keep the objects (make would delete them as intermediates and rebuild every time).
.SECONDARY: $(HOST_OBJS) $(TEST_SRCS:%.cpp=$(BUILD)/%.o)

tests: $(TEST_BINS)

test: tests
	@set -e; for t in $(TEST_BINS); do echo "== $$t"; ./$$t; done
	@if $(PYTHON) -c 'import numpy' 2>/dev/null; then \
	   echo "== tests/test_data_scripts.sh"; PYTHON=$(PYTHON) bash tests/test_data_scripts.sh; \
	 else echo "SKIP tests/test_data_scripts.sh: $(PYTHON) has no numpy"; fi
	@echo "ALL TESTS PASSED"

# ---- single-GPU search (CUDA) and its tests ----
CUDA_SRCS     := src/search_gpu.cu src/kernels/norms.cu src/kernels/distance.cu src/kernels/topk.cu
CUDA_OBJS     := $(CUDA_SRCS:%.cu=$(BUILD)/%.o)
GPU_TEST_SRCS := tests/test_search_gpu.cu tests/sift_recall.cu
GPU_TEST_BINS := $(GPU_TEST_SRCS:tests/%.cu=$(BIN)/tests/%)
SIFT_DIR      ?= data/sift1m

# Headers are listed by hand (nvcc's dependency flags vary across versions).
$(BUILD)/%.o: %.cu $(wildcard include/*.h) src/kernels/kernels.h tests/test_util.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INC) -c $< -o $@

# Static pattern rule: takes precedence over the CPU-test pattern above.
$(GPU_TEST_BINS): $(BIN)/tests/%: $(BUILD)/tests/%.o $(CUDA_OBJS) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(CUDA_LIBS)

.SECONDARY: $(CUDA_OBJS) $(GPU_TEST_SRCS:%.cu=$(BUILD)/%.o)

gpu-tests: $(GPU_TEST_BINS)

test-gpu: gpu-tests
	@echo "== $(BIN)/tests/test_search_gpu"; ./$(BIN)/tests/test_search_gpu
	@if [ -f $(SIFT_DIR)/base.fbin ]; then \
	   echo "== $(BIN)/tests/sift_recall"; ./$(BIN)/tests/sift_recall --data $(SIFT_DIR) && \
	   echo "ALL GPU TESTS PASSED"; \
	 else echo "SKIP sift_recall: $(SIFT_DIR)/base.fbin not found (bash scripts/data/download_sift1m.sh)"; \
	   echo "GPU TESTS PASSED, except test 6 (SIFT1M recall), which did not run"; fi

# ---- GPU + MPI ----
$(BIN)/hello_gpu: tests/hello_gpu.cu include/common.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INC) $(MPI_INC) $< -o $@ $(MPI_LIB) $(CUDA_LIBS)

hello: $(BIN)/hello_gpu

# ---- the engine ----
# engine.cpp and mpi_topk_op.cpp need mpi.h; they are compiled by $(CXX) like
# the other host sources. bin/vsearch links the CUDA backend with nvcc;
# bin/vsearch-cpu links a stub instead and needs no CUDA.
ENGINE_SRCS := src/engine.cpp src/mpi_topk_op.cpp
ENGINE_OBJS := $(ENGINE_SRCS:%.cpp=$(BUILD)/%.o)
# OMPI/MPICH_SKIP_MPICXX: keep the deprecated MPI C++ bindings out, so -lmpi
# is enough to link even if Open MPI was built with them.
$(ENGINE_OBJS): INC += $(MPI_INC) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

$(BIN)/vsearch: $(ENGINE_OBJS) $(BUILD)/src/gpu_searcher.o $(CUDA_OBJS) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(MPI_LIB) $(CUDA_LIBS)

$(BIN)/vsearch-cpu: $(ENGINE_OBJS) $(BUILD)/src/gpu_stub.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(MPI_LIB) $(LDLIBS) -o $@

.SECONDARY: $(ENGINE_OBJS) $(BUILD)/src/gpu_searcher.o $(BUILD)/src/gpu_stub.o

vsearch: $(BIN)/vsearch
vsearch-cpu: $(BIN)/vsearch-cpu

e1:
	@echo "The E1 programs (e1/) are not written yet." && exit 1

clean:
	rm -rf $(BUILD) $(BIN)

-include $(HOST_OBJS:.o=.d) $(TEST_SRCS:%.cpp=$(BUILD)/%.d) $(ENGINE_OBJS:.o=.d) $(BUILD)/src/gpu_stub.d
