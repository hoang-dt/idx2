#!/bin/bash
# g7/dbg.sh <field> <tol>: the v7 GPU decoder's table / warp summary (IDX2GPU_V6DBG, IDX2GPU_HOSTT) for a CPU stream
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/nsys7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V6DBG=1 IDX2GPU_HOSTT=1
$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench d $T/$1.$2.bin $T/o.raw 2 2>&1 | sort | uniq -c
