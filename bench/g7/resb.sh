#!/bin/bash
# g7/resb.sh <pattern> <binary>: registers / stack / local memory of a binary's kernels matching pattern
/usr/local/cuda-13.1.0/bin/cuobjdump --dump-resource-usage $2 2>/dev/null | grep -A1 "$1" | grep -o "Function [^:]*\|REG:[0-9]*\|STACK:[0-9]*\|SHARED:[0-9]*\|LOCAL:[0-9]*" | paste - - - - - | head
