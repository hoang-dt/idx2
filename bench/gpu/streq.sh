#!/bin/bash
# Byte-identity of the compressed streams of two configurations (env strings VAR=v,VAR2=w; "-" = none), several
# fields and tolerances: streq.sh "<envA>" "<envB>" [fields] ; env EB (colon-separated), BINA/BINB (binaries)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/streq; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
EB=$(echo ${EB:-1e-2:1e-3:1e-4:1e-5:1e-6} | tr : " ")
for F in ${3:-nyx hurricane scale miranda}; do
  case $F in
    nyx) Ar="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) Ar="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) Ar="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) Ar="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for V in A B; do
    if [ $V = A ]; then E=$1; X=${BINA:-$B}; else E=$2; X=${BINB:-$B}; fi
    rm -f $T/$V.*.bin
    ( [ "$E" != "-" ] && for kv in $(echo $E | tr , " "); do export "$kv"; done
      IDX2GPU_DUMP_STREAM=$T/$V $X $Ar 1 -1 $EB > $T/$V.out 2>&1 )
  done
  I=0
  for E in $EB; do
    R="differ"; cmp -s $T/A.$I.bin $T/B.$I.bin && R="identical"
    SA=$(stat -c %s $T/A.$I.bin 2>/dev/null); SB=$(stat -c %s $T/B.$I.bin 2>/dev/null)
    echo "$F $E: $R ($SA / $SB bytes)"
    I=$((I+1))
  done
done
