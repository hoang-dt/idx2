#!/bin/bash
# KLift3F time with lifted axes masked (IDX2GPU_LIFTAXES: timing only, output is wrong)
S=/home/scratch.duongh_ent/idx2bench
for M in 7 3 4 0; do
  echo "axes $M: $(IDX2GPU_LIFTAXES=$M bash $S/gpu_trace.sh nyx 1e-4 | grep KLift3F)"
done
