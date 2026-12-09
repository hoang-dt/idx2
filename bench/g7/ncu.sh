#!/bin/bash
# g7/ncu.sh <kernel regex> <field> <tol> [extra ncu args]: ncu of one kernel in the GPU decode of a CPU v7 stream
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/nsys7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
K=$1; F=$2; E=$3; shift 3
cuobjdump --dump-resource-usage $B 2>/dev/null | grep -A1 "$K" | grep -o "Function [^:]*\|REG:[0-9]*\|STACK:[0-9]*\|SHARED:[0-9]*\|LOCAL:[0-9]*" | paste -sd' ' | head -5
ncu --kernel-name regex:"$K" --launch-count 1 --section SpeedOfLight --section Occupancy --section LaunchStats --section WarpStateStats --section SchedulerStats "$@" $B d $T/$F.$E.bin $T/o.raw 0 2>&1 | grep -v "^==PROF==" | grep -E "Duration|Registers|Shared Memory|Block Size|Grid Size|Achieved Occupancy|Theoretical Occupancy|Stall|Warp Cycles|Issued Ipc|Eligible|No Eligible|Active Warps|Waves|Local" | head -60
