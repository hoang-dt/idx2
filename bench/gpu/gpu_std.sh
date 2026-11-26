#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for f in "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do set -- $f
$B "$D/$1" $2 $3 $4 $5 1 -1 1e-5 | grep -o 'std [0-9.e+-]* center [0-9.e+-]* tol/std 2^[0-9.-]*'
done
