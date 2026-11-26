#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=$S/results/gpu_cusz.jsonl
bash $S/gpu_build_cusz_bench.sh > /dev/null 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=/usr/local/cuda-13.1.0/lib64
rm -f $O
EB="1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6"
run() { $S/bin/cusz_bench "$1" $2 $3 $4 $5 5 lrz,spl,hicr,hitp $EB | sed "s#^{#{\"field\":\"$6\",#" >> $O; }
run "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane/TC
run "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx/temperature
run "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale/T
run "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda/velocityx
wc -l $O; cat $O | cut -c1-230
