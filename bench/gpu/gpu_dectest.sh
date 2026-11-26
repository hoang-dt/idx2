#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for st in 0 0 0 0 7; do IDX2GPU_STATS=$st $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 1.52587890625e-05 3e-6 | grep -o '"psnr":[0-9.]*\|f32tform [01]' | paste -sd' '; done
