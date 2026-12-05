#!/bin/bash
# ncu summary of one kernel (instructions, IPC, occupancy, top stall reasons): ncuk.sh <binary> <kernel regex> <skip> <field> <tol>
# (env passes through: IDX2GPU_V6=0 etc.)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu$$; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$1
case ${4:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
ncu --kernel-name regex:$2 --launch-skip ${3:-0} --launch-count 1 --set full -o $T/x --force-overwrite $B $A 1 -1 ${5:-1e-4} > /dev/null 2>&1
ncu -i $T/x.ncu-rep --page details --print-units base 2>/dev/null | grep -E "^  [a-zA-Z]|Duration|Issued Ipc|Registers Per|Achieved Occupancy|Theoretical Occ|L1/TEX Hit|L2 Hit" | head -12
ncu -i $T/x.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "smsp__inst_executed.sum |smsp__thread_inst_executed_per_inst_executed.ratio |dram__bytes_read.sum " | head -6
ncu -i $T/x.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "smsp__average_warp_latency_issue_stalled_[a-z_]*.ratio |smsp__average_warps_issue_stalled_[a-z_]*_per_issue_active.ratio " | sort -k3 -g -r | head -8
rm -rf $T
