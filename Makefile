OPENCV_PKG ?= $(shell pkg-config --exists opencv4 && echo opencv4 || echo opencv5)

CXX ?= g++
MPICXX ?= mpic++
NVCC ?= nvcc
# -arch=native targets the installed GPU; --fmad=false avoids fused multiply-add.
# --fmad=false: tanpa FMA agar pembulatan sama dengan serial x86.
NVCCFLAGS ?= -std=c++17 -arch=native --fmad=false
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS += $(shell pkg-config --cflags $(OPENCV_PKG))
LDLIBS += $(shell pkg-config --libs $(OPENCV_PKG))

SERIAL := src/serial/serial
SERIAL_O3 := src/serial/serial-o3
SERIAL_SOURCE := src/serial/serial.cpp
MPI := src/open-mpi/mpi
MPI_SOURCE := src/open-mpi/mpi.cpp
MPI_COMPARATOR := src/open-mpi/compare_images
MPI_COMPARATOR_SOURCE := src/open-mpi/compare_images.cpp
MPI_TEST := src/open-mpi/test_mpi.sh
OPENMP := src/open_mp/mp
OPENMP_SOURCE := src/open_mp/mp.cpp
OPENMP_TEST := src/open_mp/test_openmp.sh
AVX2 := src/avx2/avx2
AVX2_SOURCE := src/avx2/avx2.cpp
AVX2_TEST := src/avx2/test_avx2.sh
CUDA := src/cuda/cuda
CUDA_SOURCE := src/cuda/cuda.cu

.PHONY: help build build-o3 mpi openmp avx2 test-mpi test-openmp test-avx2 cuda test-cuda benchmark-cuda format format-check clean

help:
	@printf '%s\n' \
	  'make build        Build the serial renderer.' \
	  'make build-o3     Build the serial renderer with -O3 (CUDA baseline).' \
	  'make mpi          Build the Open MPI renderer.' \
	  'make openmp       Build the OpenMP renderer.' \
	  'make avx2         Build the AVX2 SIMD renderer (requires AVX2 CPU).' \
	  'make cuda         Build the CUDA renderer (NVIDIA GPU).' \
	  'make test-cuda    Compare serial and CUDA on small test cases.' \
	  'make benchmark-cuda Run all seven official cases on serial and CUDA.' \
	  'make test-mpi     Compare decoded serial and MPI images.' \
	  'make test-openmp  Compare decoded serial and OpenMP images.' \
	  'make format       Format C++ source files in place.' \
	  'make format-check Check C++ formatting without modifying files.' \
	  'make clean        Remove generated renderer artifacts.' \
	  '' \
	  'OpenCV package is auto-detected (opencv4, then opencv5).' \
	  'Override with OPENCV_PKG=<name> if needed.'

build: $(SERIAL)

$(SERIAL): $(SERIAL_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@

$(SERIAL_O3): $(SERIAL_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $< $(LDLIBS) -o $@

build-o3: $(SERIAL_O3)

mpi: $(MPI)

$(MPI): $(MPI_SOURCE)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@

openmp: $(OPENMP)

$(OPENMP): $(OPENMP_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $< $(LDLIBS) -o $@

avx2: $(AVX2)

# -O2 is allowed for AVX2 only (QnA #22); the serial baseline stays unoptimized.
$(AVX2): $(AVX2_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O2 -mavx2 $< $(LDLIBS) -o $@

cuda: $(CUDA)

$(CUDA): $(CUDA_SOURCE)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -O3 $< $(LDLIBS) -o $@

test-cuda: $(SERIAL_O3) $(CUDA) $(MPI_COMPARATOR)
	python3 src/cuda/test_cuda.py

benchmark-cuda: $(SERIAL_O3) $(CUDA) $(MPI_COMPARATOR)
	python3 src/cuda/test_cuda.py --benchmark

$(MPI_COMPARATOR): $(MPI_COMPARATOR_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@

test-mpi: $(SERIAL) $(MPI) $(MPI_COMPARATOR)
	bash $(MPI_TEST)

test-openmp: $(SERIAL) $(OPENMP) $(MPI_COMPARATOR)
	bash $(OPENMP_TEST)

test-avx2: $(SERIAL) $(AVX2) $(MPI_COMPARATOR)
	bash $(AVX2_TEST)

format:
	clang-format -i --style=file $(SERIAL_SOURCE) $(MPI_SOURCE) \
		$(MPI_COMPARATOR_SOURCE) $(OPENMP_SOURCE) $(AVX2_SOURCE) $(CUDA_SOURCE)

format-check:
	clang-format --dry-run --Werror --style=file $(SERIAL_SOURCE) \
		$(MPI_SOURCE) $(MPI_COMPARATOR_SOURCE) $(OPENMP_SOURCE) $(AVX2_SOURCE) $(CUDA_SOURCE)

clean:
	rm -f $(SERIAL) $(SERIAL_O3) $(MPI) $(MPI_COMPARATOR) $(OPENMP) $(AVX2) $(CUDA) src/serial/*.jpg src/serial/*.txt
