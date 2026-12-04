#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
K=${1:-KDecode}; SK=${2:-3}
ncu --kernel-name regex:$K --launch-skip $SK --launch-count 1 --set full --import-source yes -o $T/s --force-overwrite $B ${3:-"$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 1e-4} > /dev/null 2>&1
ncu -i $T/s.ncu-rep --page source --csv --print-source cuda,sass 2>/dev/null > $T/src.csv
head -c 1500 $T/src.csv; echo; wc -l $T/src.csv
