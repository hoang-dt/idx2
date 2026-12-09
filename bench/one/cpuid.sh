#!/bin/bash
# one/cpuid.sh [new bin] [ref bin]: CPU v7 streams of the new idx2V7Tool vs the reference (one/ref), byte for byte, and
# their decodes (new binary vs reference binary), for 4 fields x rel tol 1e-2..1e-6 x threads 1 and 16
S=/home/scratch.duongh_ent/idx2bench
NEW=${1:-$S/srconecpu/build-gpucheck/Source/Applications/idx2V7Tool}
REF=${2:-$S/one/ref/idx2V7Tool}
D=/tmp/idx2bench/data; T=/tmp/idx2bench/onecpu; mkdir -p $T
NS=0; NSD=0; ND=0; NDD=0
for F in nyx hurricane scale miranda; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for E in 1e-2 1e-3 1e-4 1e-5 1e-6; do
    for TH in 1 16; do
      $REF c $A $E $T/r.bin $TH 1 > $T/r.json
      $NEW c $A $E $T/n.bin $TH 1 > $T/n.json
      if cmp -s $T/r.bin $T/n.bin; then NS=$((NS+1)); R=same; else NSD=$((NSD+1)); R=DIFF; fi
      $REF d $T/r.bin $T/rd.raw $TH
      $NEW d $T/n.bin $T/nd.raw $TH
      if cmp -s $T/rd.raw $T/nd.raw; then ND=$((ND+1)); Q=same; else NDD=$((NDD+1)); Q=DIFF; fi
      echo "$F $E t$TH stream $R ($(stat -c %s $T/n.bin) bytes) decode $Q $(grep -o '"psnr":[0-9.]*' $T/n.json)"
    done
  done
done
echo "streams identical $NS differ $NSD; decodes identical $ND differ $NDD"
