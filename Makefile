# Makefile -- Distributed GPU vector search engine (CSCI 596)
#
#   make test      build and run the correctness tests (CPU-only in Phase 0)
#   make tests     build the tests without running them
#   make hello     MPI + OpenMP + CUDA + cuBLAS toolchain check (needs nvcc, MPI)
#   make vsearch   the engine (Phase 2)
#   make e1        E1 experiments (Phase 4)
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
NVCCFLAGS ?= -O3 -arch=$(ARCH) $(CXXSTD) -Xcompiler -fopenmp,-Wall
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
HOST_SRCS := src/io.cpp src/cpu_ref.cpp
HOST_OBJS := $(HOST_SRCS:%.cpp=$(BUILD)/%.o)

TEST_SRCS := tests/test_io.cpp tests/test_cpu_ref.cpp tests/test_topk_merge.cpp
TEST_BINS := $(TEST_SRCS:tests/%.cpp=$(BIN)/tests/%)

.PHONY: all tests test hello vsearch e1 clean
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

# ---- GPU + MPI ----
$(BIN)/hello_gpu: tests/hello_gpu.cu include/common.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INC) $(MPI_INC) $< -o $@ $(MPI_LIB) $(CUDA_LIBS)

hello: $(BIN)/hello_gpu

vsearch:
	@echo "bin/vsearch is built from src/engine.cu, which arrives in Phase 2." && exit 1

e1:
	@echo "The E1 programs (e1/) arrive in Phase 4." && exit 1

clean:
	rm -rf $(BUILD) $(BIN)

-include $(HOST_OBJS:.o=.d) $(TEST_SRCS:%.cpp=$(BUILD)/%.d)
