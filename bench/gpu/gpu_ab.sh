#!/bin/bash
# interleaved A/B: srcA (baseline) vs src (current), build-gpu of each
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
if [ "$1" = build ]; then
  cmake -S $S/srcA -B $S/srcA/build-gpu -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1.0/bin/nvcc -DIDX2_NVCOMP_DIR=$S/ext/nvcomp > /dev/null 2>&1
  cmake --build $S/srcA/build-gpu -j 32 --target idx2GpuBench > $S/srcA/build.log 2>&1; echo "A build $?"; exit
fi
F=${2:-"$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"}
for R in 1 2 3; do for V in A B; do
  if [ $V = A ]; then B=$S/srcA/build-gpu/Source/Cuda/idx2GpuBench; else B=$S/src/build-gpu/Source/Cuda/idx2GpuBench; fi
  echo "$V: $($B $F 3 -1 0.01 0.001 0.0001 1e-5 | grep -o '"enc_gbs":[0-9.]*,"dec_gbs":[0-9.]*' | sed 's/"enc_gbs"://; s/"dec_gbs"://' | paste -sd' ')"
done; done
