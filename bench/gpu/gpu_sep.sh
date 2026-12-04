#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for f in "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"; do set -- $f
for sep in -1; do echo "== $1 sep $sep"
$B "$D/$1" $2 $3 $4 $5 3 $sep 1e-2 1e-3 1e-4 1e-5 | grep -o '"rel_eb":[0-9.e-]*\|"bpv":[0-9.]*\|"psnr":[0-9.]*\|"enc_gbs":[0-9.]*,"dec_gbs":[0-9.]*' | paste -d' ' - - - -
done; done
