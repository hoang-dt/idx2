#!/bin/bash
D=/tmp/idx2bench/data
T=${T:-/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast}
ls -la $T
OMP_WAIT_POLICY=passive $T c "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 0.00390625 "" ${TH:-16} 1 > /tmp/idx2bench/one.txt 2>&1
echo "exit $?"
tail -5 /tmp/idx2bench/one.txt
