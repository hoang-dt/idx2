#!/bin/bash
# SASS of one kernel (mangled-name substring) from build-gpu, sm_89: sass.sh <name part> [grep pattern for counts]
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
L=/home/scratch.duongh_ent/idx2bench/src/build-gpu/Source/Cuda/libidx2Gpu.a
O=/tmp/idx2bench/sass.txt; mkdir -p /tmp/idx2bench
cuobjdump -sass -arch sm_89 $L 2>/dev/null | awk -v k="$1" '/Function : /{p = index($0, k) > 0} p' > $O
echo "lines $(wc -l < $O)"
grep -m3 "Function :" $O
P=$(echo ${2:-DADD,DMUL,DFMA,F2F,I2F.F64,F2I.F64,DSETP} | tr , "|")
grep -oE "($P)[A-Z0-9_.]*" $O | sort | uniq -c | sort -rn | head -20
