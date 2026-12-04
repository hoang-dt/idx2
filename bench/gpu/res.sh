#!/bin/bash
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=/home/scratch.duongh_ent/idx2bench/src/build-gpu/Source/Cuda/idx2GpuBench
cuobjdump --dump-resource-usage $B 2>/dev/null | grep -A1 -E "KRansDec|KUnitSyms|KRansEnc|KRecon|KEncode5" | grep -E "Function|REG" | sed 's/Function \(.\{60\}\).*/\1/' | paste - - | grep sm_89 -n | head; cuobjdump --dump-resource-usage $B 2>/dev/null | grep -A1 -E "KRansDec|KUnitSyms" | head -12
