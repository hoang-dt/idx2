#!/bin/bash
# per-warp rANS statistics (steps, symbols, units, frames, encoder/decoder cycles): wstat.sh <field> <tol> <stepbal 0/1> [build]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
[ "$4" = build ] && { cmake --build $S/src/build-gpu -j 32 --target idx2GpuBench > $S/v5build.log 2>&1; echo "build exit $?"; grep " error" $S/v5build.log | head; }
case ${1:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
IDX2GPU_STEPBAL=${3:-0} IDX2GPU_WARPSTAT=$S/results/wstat_$1_$2_$3.csv $B $A 1 -1 ${2:-1e-4} > /dev/null
wc -l $S/results/wstat_$1_$2_$3.csv
