#!/bin/bash
# CPU <-> GPU cross decoding of stream v6: xtest.sh <idx2GpuBench> <idx2V6Tool> (env KS, FIELDS h m n s, CT threads)
# per field and tolerance: GPU stream decoded by the CPU (vs the GPU's own decode), CPU stream decoded by the GPU (vs the
# CPU's own decode), bytes and PSNR of both encoders.
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; GB=$1; CT=$2; TH=${CT_THREADS:-16}
KS=${KS:-"6 12 20"}
T=/tmp/idx2uni/xt$$; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m n s}; do
  eval A=\$F_$F
  set -- $A; FILE=$1; NX=$2; NY=$3; NZ=$4; TY=$5
  I=0
  for K in $KS; do
    EB=$(python3 -I -c "print(repr(2.0**-$K))")
    G=$(IDX2GPU_DUMP_STREAM=$T/g IDX2GPU_DUMP=$T/gd $GB $A 1 -1 $EB | python3 -I -c "import json,sys; j=json.loads(sys.stdin.readline()); print(j.get('bytes'), j.get('psnr'), j.get('error',''))")
    X1=$($CT d $T/g.0.bin $T/cd.raw $TH 2>&1 | tail -1)
    C1=$($CT cmp $T/gd.0.raw $T/cd.raw $TY 2>&1)
    C=$($CT c "$FILE" $NX $NY $NZ $TY $EB $T/c.bin $TH 1 | python3 -I -c "import json,sys; j=json.loads(sys.stdin.readline()); print(j.get('bytes'), j.get('psnr'), j.get('error',''))")
    $CT d $T/c.bin $T/cc.raw $TH > /dev/null 2>&1
    X2=$($GB d $T/c.bin $T/gc.raw 2>&1 | tail -1)
    C2=$($CT cmp $T/cc.raw $T/gc.raw $TY 2>&1)
    echo "$F k$K | gpu bytes psnr: $G | cpu: $C | gpu->cpu dec: $C1 | cpu->gpu dec: $C2"
    case "$C1$C2" in *nan*|*sizes*) echo "   $X1 | $X2";; esac
    rm -f $T/*
  done
done
rm -rf $T
