#!/bin/bash
# one/gab.sh [rounds] [fields,comma] [tols:colon] [reps]: GPU v7 speed, the reference (one/ref, IDX2GPU_V7=1) vs the new
# build (srcone), interleaved; columns "v6" = the reference, "v7" = the new build (ab7v.sh)
S=/home/scratch.duongh_ent/idx2bench
export A=$S/one/ref/idx2GpuBench AENV=1 B=${NEWGB:-$S/srcone/build-gpucheck/Source/Cuda/idx2GpuBench} REPS=${4:-5}
uptime
bash $S/g7/ab7v.sh ${1:-5} ${2:-nyx,hurricane,scale,miranda} ${3:-1e-2:1e-4:1e-6}
