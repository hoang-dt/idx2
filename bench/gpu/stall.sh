#!/bin/bash
# warp-stall breakdown of one kernel: stall.sh <kernel regex> <skip> <field> <tol>
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${B:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
case ${3:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
ncu --kernel-name regex:$1 --launch-skip ${2:-0} --launch-count 1 --set full -o $T/st --force-overwrite $B $A 1 -1 ${4:-1e-4} > /dev/null 2>&1
ncu -i $T/st.ncu-rep --page details --print-units base 2>/dev/null | grep -E "^  [a-zA-Z]|Duration|DRAM Throughput|L2 Cache Throughput|L1/TEX Cache Throughput|Compute \(SM\) Throughput|Issued Ipc|Achieved Occupancy|Warp Cycles Per Issued|Block Limit (Registers|Shared|Warps)|Waves Per SM" | head -16
ncu -i $T/st.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "smsp__average_warps_issue_stalled_[a-z_]+_per_issue_active.ratio " | awk '{print $NF, $1}' | sort -rn | head -10
ncu -i $T/st.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "dram__bytes_read.sum |dram__bytes_write.sum |lts__t_bytes.sum |l1tex__t_bytes.sum |smsp__inst_executed.sum |l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum " | awk '{print $1, $NF}'
