#!/bin/bash
# streqe.sh <fields> <envB> [EB]: byte identity of idx2GpuBench.base (no env) vs the build with env B
export BINA=/home/scratch.duongh_ent/idx2bench/idx2GpuBench.base
[ -n "$3" ] && export EB=$3
bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/streq.sh - "$2" "$1"
