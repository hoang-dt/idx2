#!/bin/bash
# Build the CPU + GPU idx2 on marie: build-gpu
S=/home/scratch.duongh_ent/idx2bench/src
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
for V in gpu; do
  cmake -S $S -B $S/build-$V -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1.0/bin/nvcc -DIDX2_NVCOMP_DIR=/home/scratch.duongh_ent/idx2bench/ext/nvcomp > $S/build-$V.cmake.log 2>&1 || { tail -20 $S/build-$V.cmake.log; exit 1; }
  cmake --build $S/build-$V -j 32 --target idx2GpuBench idx2App > $S/build-$V.log 2>&1; echo "$V build exit $?"
  grep -E "error|warning: .*(idx2Gpu|Cuda)" $S/build-$V.log | head -30
done
