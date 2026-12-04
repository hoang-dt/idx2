#!/bin/bash
# RD of two encoder configurations on a fine tolerance grid (for "bytes at equal PSNR" comparisons).
# usage: rdpair.sh <out.jsonl> "<envA>" "<envB>" [fields] ; env strings are VAR=v,VAR2=w ("-" = none)
# env: EB (tolerances, colon-separated), REPS (1), BIN (binary)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=${BIN:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
O=$1; EA=$2; EBV=$3; FL=${4:-"hurricane scale nyx"}
EB=$(echo ${EB:-1e-2:3e-3:1e-3:3e-4:1e-4:3e-5:1e-5:5e-6:3e-6:2e-6:1.5e-6:1e-6:7e-7:5e-7} | tr : " ")
rm -f $O
for F in $FL; do
  case $F in
    nyx) Ar="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) Ar="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) Ar="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) Ar="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for V in A B; do
    if [ $V = A ]; then E=$EA; else E=$EBV; fi
    (
      [ "$E" != "-" ] && for kv in $(echo $E | tr , " "); do export "$kv"; done
      for T in $EB; do
        $B $Ar ${REPS:-1} -1 $T 2>/dev/null | grep '^{' | sed "s#^{#{\"f\":\"$F\",\"v\":\"$V\",#" >> $O
      done
    )
  done
done
echo "done $(wc -l < $O) rows"
