#!/bin/bash
# one field/tolerance with IDX2GPU_TIMING (host-side timings on stderr)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_TIMING=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
[ "$3" = build ] && { cmake --build $S/src/build-gpu -j 32 --target idx2GpuBench > $S/v5build.log 2>&1; echo "build exit $?"; grep -E " error" $S/v5build.log | head; }
case ${1:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
$B $A 3 -1 ${2:-1e-4} 2>&1 | cut -c1-230
