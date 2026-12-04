#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for sh in 16 40; do echo "== shift $sh"
for f in "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do set -- $f
IDX2GPU_F32_SHIFT=$sh $B "$D/$1" $2 $3 $4 $5 2 -1 1e-2 1e-3 1e-4 3e-5 1e-5 3e-6 1e-6 | grep -o '"rel_eb":[0-9.e-]*\|"bpv":[0-9.]*\|"psnr":[0-9.]*\|"enc_gbs":[0-9.]*,"dec_gbs":[0-9.]*\|f32tform [01]' | paste -d' ' - - - - -
done; done
