#!/bin/bash
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
cuobjdump -res-usage -arch sm_89 /home/scratch.duongh_ent/idx2bench/src/build-gpu/Source/Cuda/libidx2Gpu.a 2>&1 | grep -A1 "$1" | head -${2:-12}
