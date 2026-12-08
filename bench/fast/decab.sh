#!/bin/bash
# decab.sh <tool> <threads> <cases field:k ...>: decode speed, ref vs tool, alternated 3x (best of 5 each), same stream
B=/home/scratch.duongh_ent/idx2bench
T=$1; TH=$2; shift 2
D=/tmp/idx2bench/data; W=/tmp/idx2bench/decab; mkdir -p $W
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
  OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V7Tool-ref c $X $E $W/s.bin $TH 1 > /dev/null 2>&1
  R=""; N=""
  for I in 1 2 3; do
    R="$R $(OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V7Tool-ref dr $W/s.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
    N="$N $(OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')"
  done
  python3 -I -c "r=[float(x) for x in '$R'.split()]; n=[float(x) for x in '$N'.split()]; print('%-10s k%-3s %2st ref %7.1f new %7.1f MB/s  x %.3f' % ('$F', '$K', '$TH', max(r), max(n), max(n)/max(r)))"
done
