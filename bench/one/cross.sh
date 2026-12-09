#!/bin/bash
# one/cross.sh [fields] [tols]: CPU <-> GPU v7 cross decoding with the srcone build: GPU streams decoded by the CPU
# (g7/enc.sh), CPU streams decoded by the GPU (g7/xdec.sh)
S=/home/scratch.duongh_ent/idx2bench
export B=${NEWB:-$S/srcone/build-gpucheck}
echo "== GPU streams (GPU decode, CPU decode)"
bash $S/g7/enc.sh "${1:-nyx hurricane scale miranda}" "${2:-1e-2 1e-4 1e-6}"
echo "== CPU streams (CPU decode, GPU decode)"
bash $S/g7/xdec.sh "${1:-nyx hurricane scale miranda}" "${2:-1e-2 1e-4 1e-6}"
