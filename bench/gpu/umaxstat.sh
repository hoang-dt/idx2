#!/bin/bash
# candidate (possibly non-empty) unit fraction per level and tol/std, for the encoder's per-unit maxima heuristic
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_UMAXSTAT=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in nyx hurricane scale miranda; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for E in 1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 1e-6; do
    echo "$F $E: $($B $A 1 -1 $E 2>&1 | grep "umax level 0" | tail -1)"
  done
done
