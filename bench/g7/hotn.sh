#!/bin/bash
# g7/hotn.sh (no cache flush, no clock lock) <kernel regex> <field> <tol> [lines]: source lines with the most stall samples (ncu) of one kernel in the
# GPU decode of a CPU v7 stream (or B=<bench binary>, M="<bench args>" for another run)
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/nsys7; N=/tmp/idx2bench/ncu7; mkdir -p $N
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
M=${M:-"d $T/$2.$3.bin $T/o.raw 0"}
ncu --kernel-name regex:"$1" --launch-count 1 --set full --import-source yes --cache-control none --clock-control none ${NCUX} -o $N/s --force-overwrite $B $M > /dev/null 2>&1
ncu -i $N/s.ncu-rep --page source --csv --print-source cuda,sass 2>/dev/null > $N/src.csv
python3 $S/src/bench/gpu/ncu_hot.py $N/src.csv ${4:-40} 2>&1
