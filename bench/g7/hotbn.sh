#!/bin/bash
# g7/hotb.sh <kernel regex> <field> <tol> [lines]: ncu stall samples per source line of a kernel in a bench run (IDX2GPU_V7=1)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
case $2 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
export IDX2GPU_V7=1
M="$A 1 -1 $3" bash $S/g7/hotn.sh "$1" x x ${4:-40}
