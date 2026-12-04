#!/bin/bash
# resb.sh <binary> <name part> [lines]: register/stack use of kernels in a binary
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
cuobjdump -res-usage -arch sm_89 $1 2>&1 | grep -A1 "$2" | head -${3:-12}
