#!/bin/bash
# Build the GPU bench (build-gpu, FMA on, sm 86 + 89) in a tree on marie: ugpu_build.sh <tree under idx2bench> [targets]
S=/home/scratch.duongh_ent/idx2bench/$1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
[ -f $S/build-gpu/CMakeCache.txt ] || cmake -S $S -B $S/build-gpu -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1.0/bin/nvcc -DIDX2_GPU_NOFMAD=OFF \
  -DIDX2_NVCOMP_DIR=/home/scratch.duongh_ent/idx2bench/ext/nvcomp > $S/build-gpu.cmake.log 2>&1 || { tail -20 $S/build-gpu.cmake.log; exit 1; }
cmake --build $S/build-gpu -j 32 --target ${2:-idx2GpuBench} > $S/build-gpu.log 2>&1; R=$?
grep -E "error|Error" $S/build-gpu.log | head -40
echo "build exit $R"
