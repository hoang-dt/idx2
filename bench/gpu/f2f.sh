#!/bin/bash
# FP64-pipe instructions per kernel (sm_89 SASS of build-gpu): f2f.sh [name parts, comma-separated] [max lines]
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
L=/home/scratch.duongh_ent/idx2bench/src/build-gpu/Source/Cuda/libidx2Gpu.a
cuobjdump -sass -arch sm_89 $L 2>/dev/null | awk -v re="$(echo ${1:-.} | tr , "|")" '
/Function : /{ if (name != "" && n > 0) printf "%5d  %s\n", n, name; name = $3; n = 0; keep = (name ~ re); next }
keep && /(DADD|DMUL|DFMA|F2F|I2F\.F64|F2I\.F64|DSETP|F2F\.F64)/ { n++ }
END { if (name != "" && n > 0) printf "%5d  %s\n", n, name }' | sort -rn | head -${2:-40}
