#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
ncu --kernel-name regex:${1:-KEncode} --launch-skip ${2:-0} --launch-count 1 --set full --import-source yes -o $T/h --force-overwrite $B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 1 -1 1e-5 > /dev/null 2>&1
ncu -i $T/h.ncu-rep --page source --csv --print-source cuda,sass 2>/dev/null > $T/hsrc.csv
ncu -i $T/h.ncu-rep --page details --print-units base 2>/dev/null | grep -E "Duration|Registers Per|Achieved Occupancy|Block Size|Grid Size|Issued Ipc" 
python3 $S/ncu_hot.py $T/hsrc.csv 25
