#!/bin/bash
# build-gpu (+nofmad) and report errors, binary time, KLift3F/other resource usage: bld3.sh [res pattern]
S=/home/scratch.duongh_ent/idx2bench
bash $S/gpu_build.sh > /tmp/idx2bench/bld3.log 2>&1
grep -E "error|Error" /tmp/idx2bench/bld3.log | head -20
ls -la --time-style=+%T $S/src/build-gpu/Source/Cuda/idx2GpuBench | awk '{print $6, $7}'
[ -n "$1" ] && bash $S/src/bench/gpu/res2.sh "$1" ${2:-16}
true
