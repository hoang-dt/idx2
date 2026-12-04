#!/bin/bash
# Incremental build of idx2GpuBench in build-gpu (after bench/sync.sh); prints errors only
S=/home/scratch.duongh_ent/idx2bench/src
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
cmake --build $S/build-gpu -j 32 --target idx2GpuBench > $S/../encbuild.log 2>&1; E=$?
echo "build exit $E"
grep -E " error|error:" $S/../encbuild.log | head -20
[ "$1" = save ] && bash $S/bench/gpu/encab.sh save
exit $E
