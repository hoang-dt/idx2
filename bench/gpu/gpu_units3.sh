#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gunits3; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad
F="$D/nyx-temperature-[512-512-512]-Float32.raw"
IDX2_DUMP_UNITS=$T/cpu_units.txt IDX2_CHUNK_ZSTD=0 timeout 300 $B/Source/Applications/idx2App --encode "$F" --tolerance 18673.05673503875732421875 --out_dir $T/c > $T/app.log 2>&1
grep "^  sb" $T/cpu_units.txt | head -16
cd $T
IDX2GPU_PLAN_PRINT=1 timeout 100 $B/Source/Cuda/idx2GpuBench "$F" 512 512 512 f32 1 -1 0.00390625 2>&1 | grep "^plan" | head -48
