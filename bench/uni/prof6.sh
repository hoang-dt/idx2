#!/bin/bash
# Encoder (etrace6) and decoder (dtrace2) kernel times, master v5 vs a v6 build:
# prof6.sh <v6 idx2GpuBench> [cases hurricane:<eb>,...] [enc|dec|both]
S=/home/scratch.duongh_ent/idx2bench; B6=$1; C=${2:-hurricane:3.814697265625e-06,nyx:9.5367431640625e-07}
W=${3:-both}
if [ $W != dec ]; then
  for B in $S/bin/idx2GpuBench-m868 $B6; do echo "#### enc $(basename $B)"; bash $S/srcuni/bench/uni/etrace6.sh $C $B; done
fi
if [ $W != enc ]; then
  echo "#### dec (A = master v5, B = $(basename $B6))"; bash $S/srcuni/bench/gpu/dtrace2.sh $C $S/bin/idx2GpuBench-m868 $B6
fi
