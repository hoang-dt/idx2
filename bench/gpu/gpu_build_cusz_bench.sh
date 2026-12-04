#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; C=$S/ext/cuSZ; B=$C/build-marie
mkdir -p $S/bin
/usr/local/cuda-13.1.0/bin/nvcc -O3 -std=c++17 -arch=sm_89 -I$C/psz/include -I$C/portable/include -I/usr/local/cuda-13.1.0/extras/CUPTI/include \
  $S/src/bench/gpu/cusz_bench.cu -o $S/bin/cusz_bench -L$B -lcusz -lpsz_cu_utils -lpsz_cu_core -lpsz_cu_mem -Xlinker -rpath=$B -Xlinker -rpath=$B/codec/hf -Xlinker -rpath=$B/codec/fzg -Xlinker -rpath=/usr/local/cuda-13.1.0/extras/CUPTI/lib64 2>&1 | grep -v warning | head -20
ls -la $S/bin/cusz_bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/usr/local/cuda-13.1.0/lib64
$S/bin/cusz_bench "/tmp/idx2bench/data/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 3 lrz,spl,hicr,hitp 1e-4
