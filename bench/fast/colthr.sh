#!/bin/bash
# colthr.sh <cases>: 16 threads, the same column-order stream: COLTHREADS=4 (column Z in the warps) vs 99 (final sweep), alternated
B=/home/scratch.duongh_ent/idx2bench; T=$B/bin/idx2V7Tool-srcfast; D=/tmp/idx2bench/data; W=/tmp/idx2bench/colthr; mkdir -p $W
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
for C in "$@"; do
  F=${C%:*}; K=${C#*:}
  case $F in
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  OMP_WAIT_POLICY=passive taskset -c $C16 $T c $X $E $W/s.bin 16 1 > /dev/null 2>&1
  A=""; Bv=""
  for I in 1 2 3 4; do
    A="$A $(IDX2V7_COLTHREADS=4 OMP_WAIT_POLICY=passive taskset -c $C16 $T dr $W/s.bin 16 7 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
    Bv="$Bv $(IDX2V7_COLTHREADS=99 OMP_WAIT_POLICY=passive taskset -c $C16 $T dr $W/s.bin 16 7 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
  done
  python3 -I -c "a=[float(x) for x in '$A'.split()]; b=[float(x) for x in '$Bv'.split()]; print('%-10s k%-3s 16t column z %7.1f (%s) final sweep %7.1f (%s)  x %.3f' % ('$F', '$K', max(a), ' '.join('%.0f' % x for x in a), max(b), ' '.join('%.0f' % x for x in b), max(a)/max(b)))"
done
