#!/bin/bash
# ompab.sh <tool> <cases field:k:th ...>: enc / dec MB/s with OMP_WAIT_POLICY passive vs active (alternated, best of 3)
B=/home/scratch.duongh_ent/idx2bench
T=$1; shift
D=/tmp/idx2bench/data
for C in "$@"; do
  IFS=: read F K TH <<< "$C"
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
  [ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
  for R in 1 2 3; do
    for P in passive active; do
      J=$(OMP_WAIT_POLICY=$P taskset -c $CPUS $T c $X $E "" $TH 3 2>/dev/null | tail -1)
      echo "$F k$K ${TH}t $P: $(echo $J | grep -o '"enc_mbs":[0-9.]*,"dec_mbs":[0-9.]*')"
    done
  done
done
