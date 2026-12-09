#!/bin/bash
# g7/res.sh <pattern>: registers / stack / local memory of the srcg7 bench's kernels matching pattern
/usr/local/cuda-13.1.0/bin/cuobjdump --dump-resource-usage /home/scratch.duongh_ent/idx2bench/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench 2>/dev/null | grep -A1 "$1" | grep -o "Function [^:]*\|REG:[0-9]*\|STACK:[0-9]*\|SHARED:[0-9]*\|LOCAL:[0-9]*" | paste - - - - - | head
