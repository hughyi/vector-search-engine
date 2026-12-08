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
#   make e1        E1 programs bin/e1_cells and bin/e1_dim (CPU); run them with bash e1/run_e1.sh
#   make e1-gpu    bin/e1_dim_gpu, the pair histogram on the GPU (needs nvcc)
#   make bintool   bin/bintool: convert SIFT1M to fbin/ibin, crop and inspect data files
#   make e6        bin/e6_ivf, the IVF experiment (CPU); run it with bash e6/run_e6.sh
#   make figures   bin/figures: draws docs/figures/*.svg from bench/results/*.csv
#   make clean
#
# Discovery:  module purge; module load usc; module load cuda; make test
# macOS (no CUDA; Apple clang has no -fopenmp):  make test CXX=g++-16
#
# All settings below can be overridden on the command line, e.g. make ARCH=sm_86.

# GPU architecture: A100 = sm_80, A40 = sm_86, L40S = sm_89
ARCH      ?= sm_80
NVCC      ?= nvcc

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
HOST_SRCS := src/io.cpp src/bin_tools.cpp src/cpu_ref.cpp src/options.cpp src/results_csv.cpp \
             src/cpu_searcher.cpp src/ivf/kmeans.cpp src/ivf/ivf.cpp
HOST_OBJS := $(HOST_SRCS:%.cpp=$(BUILD)/%.o)

TEST_SRCS := tests/test_io.cpp tests/test_cpu_ref.cpp tests/test_topk_merge.cpp \
             tests/test_options.cpp tests/test_results_csv.cpp tests/test_e1.cpp tests/test_ivf.cpp \
             tests/test_figures.cpp
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BIN)/tests/%)

# E1 (cell lists and pair distances in d dimensions): shared code, linked by
# the E1 programs and by tests/test_e1. The CPU builds link a stub for the
# GPU histogram; bin/e1_dim_gpu links e1/pair_dist_hist.cu instead.
E1_OBJS      := $(BUILD)/e1/cells.o $(BUILD)/e1/pairs.o
E1_STUB_OBJ  := $(BUILD)/e1/pair_hist_stub.o
E1_CUDA_OBJ  := $(BUILD)/e1/pair_dist_hist.o

.PHONY: all tests test gpu-tests test-gpu hello vsearch vsearch-cpu e1 e1-gpu e6 figures bintool clean
.DEFAULT_GOAL := all

all: tests

# ---- host objects and CPU tests ----
$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXSTD) $(CXXFLAGS) $(OMPFLAGS) $(INC) -MMD -MP -c $< -o $@

$(BIN)/tests/%: $(BUILD)/tests/%.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# test_e1 also needs the E1 code (an explicit rule wins over the pattern above).
$(BIN)/tests/test_e1: $(BUILD)/tests/test_e1.o $(E1_OBJS) $(E1_STUB_OBJ) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# Keep the objects (make would delete them as intermediates and rebuild every time).
.SECONDARY: $(HOST_OBJS) $(TEST_SRCS:%.cpp=$(BUILD)/%.o) $(E1_OBJS) $(E1_STUB_OBJ)

tests: $(TEST_BINS)

test: tests
	@set -e; for t in $(TEST_BINS); do echo "== $$t"; ./$$t; done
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

# E1's GPU pair histogram, checked count for count against the CPU one.
$(E1_CUDA_OBJ) $(BUILD)/tests/test_e1_gpu.o: e1/e1.h
$(BIN)/tests/test_e1_gpu: $(BUILD)/tests/test_e1_gpu.o $(E1_CUDA_OBJ) $(E1_OBJS) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(CUDA_LIBS)

.SECONDARY: $(E1_CUDA_OBJ) $(BUILD)/tests/test_e1_gpu.o

gpu-tests: $(GPU_TEST_BINS) $(BIN)/tests/test_e1_gpu

test-gpu: gpu-tests
	@echo "== $(BIN)/tests/test_search_gpu"; ./$(BIN)/tests/test_search_gpu
	@echo "== $(BIN)/tests/test_e1_gpu"; ./$(BIN)/tests/test_e1_gpu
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

# ---- E1 programs ----
$(BIN)/e1_cells: $(BUILD)/e1/cell_occupancy.o $(E1_OBJS) $(E1_STUB_OBJ) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BIN)/e1_dim: $(BUILD)/e1/dimension.o $(E1_OBJS) $(E1_STUB_OBJ) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BIN)/e1_dim_gpu: $(BUILD)/e1/dimension.o $(E1_OBJS) $(E1_CUDA_OBJ) $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(CUDA_LIBS)

.SECONDARY: $(BUILD)/e1/cell_occupancy.o $(BUILD)/e1/dimension.o

e1: $(BIN)/e1_cells $(BIN)/e1_dim
e1-gpu: $(BIN)/e1_dim_gpu

# ---- data tool ----
$(BIN)/bintool: $(BUILD)/src/bintool.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

.SECONDARY: $(BUILD)/src/bintool.o

bintool: $(BIN)/bintool

# ---- E6 (IVF on the CPU) and the figures ----
$(BIN)/e6_ivf: $(BUILD)/e6/ivf_bench.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

FIG_OBJS := $(BUILD)/viz/svgplot.o $(BUILD)/viz/figures.o
$(BIN)/figures: $(FIG_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

# test_figures checks the plotting helpers and the scaling fits.
$(BIN)/tests/test_figures: $(BUILD)/tests/test_figures.o $(BUILD)/viz/svgplot.o $(HOST_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OMPFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

.SECONDARY: $(BUILD)/e6/ivf_bench.o $(FIG_OBJS)

e6: $(BIN)/e6_ivf
figures: $(BIN)/figures

clean:
	rm -rf $(BUILD) $(BIN)

-include $(HOST_OBJS:.o=.d) $(TEST_SRCS:%.cpp=$(BUILD)/%.d) $(ENGINE_OBJS:.o=.d) $(BUILD)/src/gpu_stub.d \
         $(E1_OBJS:.o=.d) $(E1_STUB_OBJ:.o=.d) $(BUILD)/e1/cell_occupancy.d $(BUILD)/e1/dimension.d \
         $(BUILD)/src/bintool.d $(BUILD)/e6/ivf_bench.d $(FIG_OBJS:.o=.d)
