#!/bin/bash
# g7/ncub.sh <kernel regex> <field> <tol>: ncu summary (duration, occupancy, stalls, issue) of a kernel in a bench run (V7)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH IDX2GPU_V7=${V7:-1}
case $2 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
B=${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
ncu --kernel-name regex:"$1" --launch-skip ${SKIP:-1} --launch-count 1 --section SpeedOfLight --section Occupancy --section LaunchStats --section WarpStateStats --section SchedulerStats --section MemoryWorkloadAnalysis $B $A 1 -1 $3 2>&1 | grep -v "^==PROF==" | grep -E "Duration|Registers|Block Size|Grid Size|Achieved Occupancy|Theoretical Occupancy|Stall|Warp Cycles|Issued Ipc|Eligible|Active Warps|Waves|L2 Hit|Mem Busy|Memory Throughput|DRAM Throughput|Compute .SM. Throughput|Block Limit" | head -40
