#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu
bash $S/gpu_ncusass.sh $1 ${2:-0} "$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32 1 -1 ${3:-1e-4}" > /dev/null 2>&1
ncu -i $T/s.ncu-rep --page details --print-units base 2>/dev/null | grep -E "^    Duration|Achieved Occupancy|Registers Per|Memory Throughput|Compute \(SM\) Throughput" | head
python3 $S/src/bench/gpu/ncu_hot.py $T/src.csv 2>&1 | head -${4:-20}
