#!/bin/bash
# g7/sass.sh <mangled name part> [out]: SASS of one kernel of the srcg7 bench binary
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${B:-/home/scratch.duongh_ent/idx2bench/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
O=${2:-/home/scratch.duongh_ent/idx2bench/g7/sass.txt}
cuobjdump -sass -fun "$1" $B > $O 2>&1; wc -l $O
