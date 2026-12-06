#!/bin/bash
# GPU stream sizes and their breakdown at rel tol 2^-k: gpusizes.sh <idx2GpuBench> <out jsonl> (env KS)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; B=$1; O=$2; rm -f $O
KS=${KS:-"6 9 12 16 20"}
EB=$(python3 -I -c "print(' '.join(repr(2.0**-k) for k in [$(echo $KS | tr ' ' ',')]))")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
run() { $B "$1" $2 $3 $4 $5 1 -1 $EB | sed "s#^{#{\"field\":\"$6\",#" >> $O; }
run "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane/TC
run "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda/velocityx
run "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx/temperature
run "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale/T
wc -l $O
