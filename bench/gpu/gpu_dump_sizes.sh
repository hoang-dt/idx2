#!/bin/bash
# dump per-unit plane sizes + exponents of the GPU coder for the size-table study
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=$S/results/gpusizes; mkdir -p $O
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
d() { for E in 1e-2 1e-3 1e-4 1e-5 1e-6; do IDX2GPU_DUMP_SIZES=$O/$6.$E.bin $B "$1" $2 $3 $4 $5 1 -1 $E | cut -c1-120; done; }
d "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane
d "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx
d "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale
d "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda
ls -la $O
