#!/bin/bash
# g7/same.sh <binA> <binB> [fields] [tols]: GPU v7 streams of two bench binaries byte-identical? (IDX2GPU_V7=1)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/same7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=1
BA=$1; BB=$2
for F in ${3:-nyx hurricane scale miranda}; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for E in ${4:-1e-2 1e-4 1e-6}; do
    rm -f $T/a.0.bin $T/b.0.bin
    IDX2GPU_DUMP_STREAM=$T/a $BA $A 1 -1 $E > /dev/null 2>&1
    IDX2GPU_DUMP_STREAM=$T/b $BB $A 1 -1 $E > /dev/null 2>&1
    if cmp -s $T/a.0.bin $T/b.0.bin; then R=same; else R=DIFFERENT; fi
    printf "%-10s %s %s (%s bytes)\n" $F $E $R $(stat -c %s $T/b.0.bin 2>/dev/null)
  done
done
