#!/bin/bash
# g7/hostt.sh <field> <tol> [env VAR=V,...]: the v7 encoder's host timing / unit counts (IDX2GPU_HOSTT) of one bench run
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=1 IDX2GPU_HOSTT=1
[ -n "$3" ] && export $(echo $3 | tr , ' ')
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench} $A 1 -1 $2 2>&1 >/dev/null | grep "v7 enc" | tail -2
