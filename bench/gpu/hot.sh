#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu
bash $S/gpu_ncusass.sh $1 ${2:-0} "$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32 1 -1 1e-4" > /dev/null 2>&1
python3 $S/src/bench/gpu/ncu_hot.py $T/src.csv 2>&1 | head -40
