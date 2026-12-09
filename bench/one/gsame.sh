#!/bin/bash
# one/gsame.sh [binA] [binB] [fields] [tols]: GPU v7 streams and GPU decodes of two idx2GpuBench binaries identical?
# (default: one/ref vs srcone; the reference binary needs IDX2GPU_V7=1, the new one ignores it)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gsame; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=1
BA=${1:-$S/one/ref/idx2GpuBench}; BB=${2:-$S/srcone/build-gpucheck/Source/Cuda/idx2GpuBench}
for F in ${3:-nyx hurricane scale miranda}; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for E in ${4:-1e-2 1e-3 1e-4 1e-5 1e-6}; do
    rm -f $T/a* $T/b*
    IDX2GPU_DUMP_STREAM=$T/a IDX2GPU_DUMP=$T/ad $BA $A 1 -1 $E > $T/a.json 2>&1
    IDX2GPU_DUMP_STREAM=$T/b IDX2GPU_DUMP=$T/bd $BB $A 1 -1 $E > $T/b.json 2>&1
    if cmp -s $T/a.0.bin $T/b.0.bin; then R=same; else R=DIFFERENT; fi
    DA=$(ls $T/ad* 2>/dev/null | head -1); DB=$(ls $T/bd* 2>/dev/null | head -1)
    if [ -n "$DA" ] && [ -n "$DB" ] && cmp -s "$DA" "$DB"; then RD=same; else RD="DIFFERENT($DA,$DB)"; fi
    printf "%-10s %s stream %s (%s bytes), decode %s\n" $F $E $R "$(stat -c %s $T/b.0.bin 2>/dev/null)" "$RD"
  done
done
