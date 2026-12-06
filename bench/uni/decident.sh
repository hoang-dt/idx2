#!/bin/bash
# GPU decodes of two builds identical (IDX2GPU_DUMP arrays, same streams): decident.sh <binA> <binB> [fields] [rel tols]
D=/tmp/idx2bench/data; A=$1; B=$2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/did$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
EB=${4:-"0.015625 2.44140625e-04 3.814697265625e-06 9.5367431640625e-07"}
for F in ${3:-h m n s}; do
  eval X=\$F_$F
  IDX2GPU_DUMP=$T/a IDX2GPU_DUMP_STREAM=$T/sa $A $X 1 -1 $EB > /dev/null 2>&1
  IDX2GPU_DUMP=$T/b IDX2GPU_DUMP_STREAM=$T/sb $B $X 1 -1 $EB > /dev/null 2>&1
  for I in 0 1 2 3; do
    S=$(cmp -s $T/sa.$I.bin $T/sb.$I.bin && echo same || echo DIFF)
    R=$(cmp -s $T/a.$I.raw $T/b.$I.raw && echo same || echo DIFF)
    echo "$F tol#$I stream $S decode $R"
  done
  rm -f $T/*
done
rm -rf $T
