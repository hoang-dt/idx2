#!/bin/bash
# source-level stall hot spots of one kernel: hotk.sh <kernel regex> [skip] [field] [tol]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu
case ${3:-nyx} in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
bash $S/gpu_ncusass.sh $1 ${2:-0} "$A 1 -1 ${4:-1e-4}" > /dev/null 2>&1
python3 $S/src/bench/gpu/ncu_hot.py $T/src.csv 2>&1 | head -${5:-45}
