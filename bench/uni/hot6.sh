#!/bin/bash
# Source-line hot spots (stall samples, executed instructions) of one kernel: hot6.sh <binary> <kernel regex> <skip>
# <field> <tol> [lines] (BYINST=1: sorted by executed instructions)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu6$$; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
case $4 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
ncu --kernel-name regex:$2 --launch-skip $3 --launch-count 1 --set full --import-source yes -o $T/s --force-overwrite $1 $A 1 -1 $5 > /dev/null 2>&1
ncu -i $T/s.ncu-rep --page source --csv --print-source cuda,sass 2>/dev/null > $T/src.csv
python3 $S/srcuni/bench/gpu/ncu_hot.py $T/src.csv ${6:-40}
rm -rf $T
