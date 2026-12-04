#!/bin/bash
# ncu summary of one kernel on a chosen field/tolerance: ncux.sh <kernel regex> <skip> <field> <tol>
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
case ${3:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
ncu --kernel-name regex:$1 --launch-skip ${2:-0} --launch-count 1 --set full -o $T/x --force-overwrite $B $A 1 -1 ${4:-1e-4} > /dev/null 2>&1
ncu -i $T/x.ncu-rep --page details --print-units base 2>/dev/null | grep -E "^  [a-zA-Z]|Duration|DRAM Throughput|Compute \(SM\) Throughput|Issued Ipc|Registers Per|Achieved Occupancy|Theoretical Occ" | head -12
ncu -i $T/x.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active |sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active |sm__inst_executed_pipe_fma.avg.pct|sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active |sm__inst_executed_pipe_alu.avg.pct|dram__bytes_read.sum |dram__bytes_write.sum |sm__pipe_shared_cycles_active.avg.pct|smsp__inst_executed.sum " | head -12
