#!/bin/bash
# GPU stream identity between two idx2GpuBench builds (same env): gpuident.sh <binA> <binB> (env KS, FIELDS; ENVB="VAR=x ..." for B)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1; B=$2
KS=${KS:-"6 12 16 20"}
EB=$(python3 -I -c "print(' '.join(repr(2.0**-k) for k in [$(echo $KS | tr ' ' ',')]))")
T=/tmp/idx2uni/gi$$; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m n s}; do
  eval X=\$F_$F
  IDX2GPU_DUMP_STREAM=$T/a $A $X 2 -1 $EB > /dev/null
  env $ENVB IDX2GPU_DUMP_STREAM=$T/b $B $X 2 -1 $EB > /dev/null
  R="$F:"
  I=0
  for K in $KS; do
    if cmp -s $T/a.$I.bin $T/b.$I.bin; then R="$R k$K same"; else R="$R k$K DIFF($(stat -c %s $T/a.$I.bin) $(stat -c %s $T/b.$I.bin))"; fi
    I=$((I + 1))
  done
  echo "$R"
  rm -f $T/*.bin
done
rm -rf $T
