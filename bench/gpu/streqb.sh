#!/bin/bash
# streqb.sh <fields> [EB]: byte identity of idx2GpuBench.base (A) vs the build (B), same env
export BINA=/home/scratch.duongh_ent/idx2bench/idx2GpuBench.base
[ -n "$2" ] && export EB=$2
bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/streq.sh - - "$1"
