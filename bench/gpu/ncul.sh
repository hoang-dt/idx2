#!/bin/bash
# list launches of a kernel: ncul.sh <regex> <count> [field] [tol]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
case ${3:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
ncu --kernel-name regex:$1 --launch-count ${2:-8} --metrics gpu__time_duration.sum,launch__grid_size --csv $B $A 1 -1 ${4:-1e-4} 2>/dev/null | grep -E '^"[0-9]' | awk -F'","' '{print $1, $9, $(NF-2), $NF}' | tr -d '"'
