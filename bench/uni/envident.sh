#!/bin/bash
# GPU streams and decodes of one build identical under two env settings: envident.sh <bin> <VAR=a> <VAR=b> [fields] [rel tols]
D=/tmp/idx2bench/data; B=$1; EA=$2; EB=$3
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/eid$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
TOLS=${5:-"0.015625 2.44140625e-04 3.814697265625e-06 9.5367431640625e-07"}
N=$(echo $TOLS | wc -w)
for F in ${4:-h m n s}; do
  eval X=\$F_$F
  env $EA IDX2GPU_DUMP_STREAM=$T/sa $B $X 1 -1 $TOLS > /dev/null 2>&1
  env $EB IDX2GPU_DUMP_STREAM=$T/sb $B $X 1 -1 $TOLS > /dev/null 2>&1
  for I in $(seq 0 $((N - 1))); do
    S=$(cmp -s $T/sa.$I.bin $T/sb.$I.bin && echo same || echo DIFF)
    echo "$F tol#$I stream $S"
  done
  rm -f $T/*
done
rm -rf $T
