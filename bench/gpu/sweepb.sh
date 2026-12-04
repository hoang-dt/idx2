#!/bin/bash
# idx2 GPU RD + speed sweep on the cuSZ fields and error bounds (same GPU, same timing rules as gpu_cusz_sweep.sh)
# usage: gpu_sweep.sh [build variant (gpu|gpu-nofmad)] [output name]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
V=${1:-gpu}; O=$S/results/${2:-gpu_idx2}.jsonl
B=${BIN:-$S/src/build-$V/Source/Cuda/idx2GpuBench}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
rm -f $O
EB="1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6"
run() { $B "$1" $2 $3 $4 $5 5 -1 $EB | sed "s#^{#{\"field\":\"$6\",#" >> $O; }
run "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane/TC
run "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx/temperature
run "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale/T
run "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda/velocityx
wc -l $O; cut -c1-260 $O
