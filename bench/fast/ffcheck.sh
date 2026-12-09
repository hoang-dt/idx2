#!/bin/bash
# ffcheck.sh <tool> <VAR> <threads> <cases field:k ...>: streams with VAR=0 vs default: sizes; their decodes identical?
B=/home/scratch.duongh_ent/idx2bench
T=$1; VAR=$2; TH=$3; shift 3
D=/tmp/idx2bench/data; W=/tmp/idx2bench/ffc; mkdir -p $W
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
  env $VAR=0 OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s0.bin $TH 1 > $W/j0.txt 2>&1
  OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s1.bin $TH 1 > $W/j1.txt 2>&1
  OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s0.bin $W/o0.raw $TH
  OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s1.bin $W/o1.raw $TH
  cmp -s $W/o0.raw $W/o1.raw && DS=same || DS=DIFF
  echo "$F k$K ${TH}t: bytes $(stat -c %s $W/s0.bin) -> $(stat -c %s $W/s1.bin), decodes $DS, psnr $(grep -o '"psnr":[0-9.]*' $W/j0.txt) $(grep -o '"psnr":[0-9.]*' $W/j1.txt)"
done
