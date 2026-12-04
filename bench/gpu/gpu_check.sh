#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad/Source/Cuda/idx2GpuCheck
$B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 0.00390625
$B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 0.000244140625
