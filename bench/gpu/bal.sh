#!/bin/bash
# warp-partition weights: KBfs (decode) and KRansEnc (encode) times per (BALFR, BALSY)
S=/home/scratch.duongh_ent/idx2bench
for F in nyx hurricane miranda; do
for W in "1 0" "3 1" "6 1" "3 2"; do
  set -- $W
  echo "$F frames x ($1 + max d) + $2 symbols: $(IDX2GPU_BALFR=$1 IDX2GPU_BALSY=$2 bash $S/gpu_nsys.sh $F 1e-4 | grep -E 'KBfs|KRansEnc' | awk '{print $2}' | tr '\n' ' ')"
done; done
