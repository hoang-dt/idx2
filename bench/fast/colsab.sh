#!/bin/bash
# colsab.sh <threads> <cases>: decode speed with IDX2V7_COLS=0 vs 1 (each its own stream), alternated, best of 5
B=/home/scratch.duongh_ent/idx2bench; T=$B/bin/idx2V7Tool-srcfast; D=/tmp/idx2bench/data; W=/tmp/idx2bench/colsab; mkdir -p $W
TH=$1; shift
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for C in "$@"; do
  F=${C%:*}; K=${C#*:}
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  IDX2V7_COLS=0 OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s0.bin $TH 1 > /dev/null 2>&1
  IDX2V7_COLS=1 OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s1.bin $TH 1 > /dev/null 2>&1
  A=""; Bv=""
  for I in 1 2 3; do
    A="$A $(IDX2V7_COLS=0 OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s0.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
    Bv="$Bv $(IDX2V7_COLS=1 OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s1.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
  done
  python3 -I -c "a=[float(x) for x in '$A'.split()]; b=[float(x) for x in '$Bv'.split()]; print('%-10s k%-3s %2st cols0 %7.1f cols1 %7.1f MB/s  x %.3f' % ('$F', '$K', '$TH', max(a), max(b), max(b)/max(a)))"
done
