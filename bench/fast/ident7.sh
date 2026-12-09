#!/bin/bash
# ident7.sh <idx2V7Tool> [ks] [fields] [threads]: the new lifting (default) vs IDX2V7_LIFT=0: encoded streams
# identical? decodes identical (IDX2V7_INVZFIRST=1 vs old)? PSNR old / new (XY then Z inverse)
B=/home/scratch.duongh_ent/idx2bench
T=$1; KS=${2:-"8 16"}; FL=${3:-"hurricane miranda nyx scale"}; TH=${4:-1}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/ident7; mkdir -p $W
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    IDX2V7_LIFT=0 OMP_WAIT_POLICY=passive $T c $X $E $W/s0.bin $TH 1 > $W/j0.txt 2>/dev/null
    OMP_WAIT_POLICY=passive $T c $X $E $W/s1.bin $TH 1 > $W/j1.txt 2>/dev/null
    cmp -s $W/s0.bin $W/s1.bin && SE=same || SE=DIFF
    IDX2V7_LIFT=0 OMP_WAIT_POLICY=passive $T d $W/s1.bin $W/d0.raw $TH
    IDX2V7_INVZFIRST=1 OMP_WAIT_POLICY=passive $T d $W/s1.bin $W/d1.raw $TH
    cmp -s $W/d0.raw $W/d1.raw && SD=same || SD=DIFF
    P0=$(python3 -I -c "import json,sys; j=json.load(open('$W/j0.txt')); print(j['bytes'], j['psnr'], j['enc_mbs'], j['dec_mbs'])")
    P1=$(python3 -I -c "import json,sys; j=json.load(open('$W/j1.txt')); print(j['bytes'], j['psnr'], j['enc_mbs'], j['dec_mbs'])")
    echo "$F k$K ${TH}t enc $SE dec(zfirst vs old) $SD | old: $P0 | new: $P1"
  done
done
