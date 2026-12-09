#!/bin/bash
# g7/hostd.sh <field> <tol> [6|7]: the decoder's host timing lines (IDX2GPU_HOSTT) of one bench run (reps 3)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_HOSTT=1
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
if [ "${3:-7}" = 6 ]; then B=$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench; V=0; else B=$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench; V=1; fi
IDX2GPU_V7=$V $B $A 3 -1 $2 2>&1 >/dev/null | grep -i "host" | grep -v "enc host" | tail -4
