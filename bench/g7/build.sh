#!/bin/bash
# g7/build.sh [tree] [targets]: CUDA build of the gpu-v7 tree (srcg7) in build-gpucheck: idx2GpuBench + idx2V7Tool
S=${1:-/home/scratch.duongh_ent/idx2bench/srcg7}
T=${2:-"idx2GpuBench idx2V7Tool"}
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
if [ ! -f $S/build-gpucheck/CMakeCache.txt ]; then
cmake -S $S -B $S/build-gpucheck -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1.0/bin/nvcc -DIDX2_NVCOMP_DIR=/home/scratch.duongh_ent/idx2bench/ext/nvcomp > $S/build-gpucheck.cmake.log 2>&1 || { tail -20 $S/build-gpucheck.cmake.log; exit 1; }
fi
cmake --build $S/build-gpucheck -j 32 --target $T > $S/build-gpucheck.log 2>&1; echo "build exit $?"
grep -E "error|warning.*idx2GpuV7|nvcc fatal" $S/build-gpucheck.log | head -30
