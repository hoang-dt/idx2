#!/bin/bash
# g7/plan.sh <field> <tol>: the plan of a CPU v7 stream (IDX2GPU_PLANDUMP)
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/nsys7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_PLANDUMP=1
$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench d $T/$1.$2.bin $T/o.raw 0 2>&1 | grep -v "chunk" | head -20
