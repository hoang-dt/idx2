#!/bin/bash
# g7/fn.sh <pattern>: the mangled names of the kernels matching pattern in the srcg7 bench
/usr/local/cuda-13.1.0/bin/cuobjdump -sass /home/scratch.duongh_ent/idx2bench/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench 2>/dev/null | grep -o "Function : [^ ]*$1[^ ]*" | head
