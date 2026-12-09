#!/bin/bash
# study.sh <idx2V6Tool> [ks] [fields] [schemes]: dump the quantized values of each point (IDX2V6_DUMPQ) and run the
# coding-efficiency study (srcfast/bench/fast/study.cpp) against the v6 stream bytes.
B=/home/scratch.duongh_ent/idx2bench
T=$1; KS=${2:-"8 12 16"}; FL=${3:-"hurricane miranda nyx scale"}; SCH=${4:-""}
D=/tmp/idx2bench/data; Q=/tmp/idx2bench/q
mkdir -p $Q
g++ -O2 -march=native -std=c++17 $B/srcfast/bench/fast/study.cpp -o $B/fast/study || exit 1
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    rm -f $Q/$F.k$K.q
    L=$(IDX2V6_DUMPQ=$Q/$F.k$K.q IDX2V6_PROF=1 $T c $X $E "" 1 0 2>&1 | grep "v6 bytes")
    TOT=$(echo $L | awk '{print $4}')
    echo "== $F k$K: $L"
    $B/fast/study $Q/$F.k$K.q $TOT $SCH
  done
done
