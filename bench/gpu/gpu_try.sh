#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-${1:-gpu-nofmad}/Source/Cuda/idx2GpuBench
$B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 2 -1 0.00390625 0.000244140625 1.52587890625e-05 2>&1 | cut -c1-400
$B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 2 -1 0.00390625 0.000244140625 1.52587890625e-05 2>&1 | cut -c1-400
