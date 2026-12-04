#!/bin/bash
# memory metrics of one kernel (from the last full ncu report r.ncu-rep of gpu_ncu.sh)
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/ncu
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
bash $S/gpu_ncu.sh $1 ${2:-0} > /dev/null 2>&1
ncu -i $T/r.ncu-rep --page details --print-units base 2>/dev/null | grep -E "DRAM Throughput|L1/TEX Hit|L2 Hit|Mem Busy|Max Bandwidth|L2 Compression|DRAM Bandwidth|Duration|dram__bytes|Mem Pipes|L1/TEX Cache Throughput|L2 Cache Throughput" | head -20
ncu -i $T/r.ncu-rep --page raw --print-units base 2>/dev/null | grep -E "dram__bytes_read.sum |dram__bytes_write.sum |lts__t_sectors_srcunit_tex_op_read.sum |lts__t_sectors_srcunit_tex_op_write.sum |l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum |smsp__inst_executed.sum " | head
