#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gunits2; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad
F="$D/nyx-temperature-[512-512-512]-Float32.raw"
IDX2_DUMP_UNITS=$T/cpu_units.txt IDX2_CHUNK_ZSTD=0 timeout 300 $B/Source/Applications/idx2App --encode "$F" --tolerance 18673.05673503875732421875 --out_dir $T/c > $T/app.log 2>&1
echo "cpu coarse units (level sub bx by bz V bits wprod maxabs):"
awk '$1==3 && $3==0 && $4==0 && $5==0' $T/cpu_units.txt | head -12
cd $T
IDX2GPU_CHECK_PRINT=1 timeout 400 $B/Source/Cuda/idx2GpuCheck "$F" 512 512 512 f32 0.00390625 > $T/check.log 2>&1
grep "coarse unit" $T/check.log | head -12
