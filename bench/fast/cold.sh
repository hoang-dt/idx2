#!/bin/bash
D=/tmp/idx2bench/data; T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for V in "IDX2V7_COLS=0" "IDX2V7_COLDBG=2" "IDX2V7_COLDBG=1" "IDX2V7_COLDBG=0"; do
  echo -n "$V: "; env $V OMP_WAIT_POLICY=passive $T c "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 0.00390625 "" 1 1 | cut -c1-140
done
