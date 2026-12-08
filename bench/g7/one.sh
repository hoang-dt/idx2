#!/bin/bash
# g7/one.sh <field> <tol> [env VAR=V ...]: one GPU bench run (IDX2GPU_V7=1), stdout + stderr
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=${V7:-1}
F=$1; E=$2; shift 2
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
env "$@" ${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench} $X ${REPS:-1} -1 $E 2>&1 | head -${N:-20}
