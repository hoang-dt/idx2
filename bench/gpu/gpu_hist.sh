#!/bin/bash
# Study: histograms of (class, parent plane, d) of the coded tree nodes (IDX2GPU_HIST) on the 4 cuSZ fields
# usage: gpu_hist.sh [build variant] -> results/hist_<field>.bin + results/hist_<field>.jsonl
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
V=${1:-gpu}
B=$S/src/build-$V/Source/Cuda/idx2GpuBench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
EB="1e-2 1e-3 1e-4 1e-5 1e-6"
run() {
  rm -f $S/results/hist_$6.bin
  IDX2GPU_HIST=$S/results/hist_$6.bin $B "$1" $2 $3 $4 $5 1 -1 $EB > $S/results/hist_$6.jsonl
}
run "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane
run "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx
run "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale
run "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda
ls -la $S/results/hist_*
