#!/bin/bash
# one/refbuild.sh: build the reference (gpu-v7 0bf85f9, tree srcg7, build-gpucheck) idx2App, idx2Bench, idx2GpuBench,
# idx2V7Tool and copy them to one/ref
S=/home/scratch.duongh_ent/idx2bench
bash $S/g7/build.sh $S/srcg7 "idx2App idx2Bench idx2GpuBench idx2V7Tool"
mkdir -p $S/one/ref
for B in idx2App idx2Bench idx2V7Tool; do cp $S/srcg7/build-gpucheck/Source/Applications/$B $S/one/ref/ 2>/dev/null || find $S/srcg7/build-gpucheck -name $B -type f -exec cp {} $S/one/ref/ \; ; done
cp $S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench $S/one/ref/
ls -la $S/one/ref
