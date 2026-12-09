#!/bin/bash
# gpucheck.sh: configure + build the CUDA targets of srcfast (PR tree) in build-gpucheck (does not touch src)
S=${1:-/home/scratch.duongh_ent/idx2bench/srcfast}
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
cmake -S $S -B $S/build-gpucheck -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1.0/bin/nvcc -DIDX2_NVCOMP_DIR=/home/scratch.duongh_ent/idx2bench/ext/nvcomp > $S/build-gpucheck.cmake.log 2>&1 || { tail -20 $S/build-gpucheck.cmake.log; exit 1; }
cmake --build $S/build-gpucheck -j 32 --target idx2GpuBench idx2App > $S/build-gpucheck.log 2>&1; echo "build exit $?"
grep -E "error|Unknown option|nvcc fatal" $S/build-gpucheck.log | head -20
grep -o "\-mbmi2[^ ]*\|-mavx2" $S/build-gpucheck/Source/Cuda/CMakeFiles/idx2Gpu.dir/flags.make 2>/dev/null | sort | uniq -c
