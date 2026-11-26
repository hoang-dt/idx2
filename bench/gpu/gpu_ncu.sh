#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
K=${1:-KEncode}
ncu --kernel-name regex:$K --launch-skip ${2:-0} --launch-count 1 --set full -o $T/r --force-overwrite $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 1e-4 > /dev/null 2>&1
ncu -i $T/r.ncu-rep --page details --print-units base 2>/dev/null | grep -E "Duration|Achieved Occupancy|Theoretical Occupancy|Registers Per|Shared Memory Config|Dynamic Shared|Block Size|Grid Size|Compute \(SM\) Throughput|Memory Throughput|Warp Cycles Per Issued|Issued Ipc|Block Limit|Stall|One or More Eligible|No Eligible" | head -40
ncu -i $T/r.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "smsp__pcsamp_warps_issue_stalled_(barrier|long_scoreboard|short_scoreboard|wait|math_pipe|mio_throttle|lg_throttle|not_selected|selected|branch|no_instruction|membar|dispatch|drain|sleeping|tex)\b" | head -20
