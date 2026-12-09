#!/bin/bash
# scal.sh <tool> <field> <k> <threads list>: decode stage lines per thread count (cores: the first N of pick_cores 16)
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; shift 3
D=/tmp/idx2bench/data
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
E=$(python3 -I -c "print(repr(2.0**-$K))")
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
for TH in "$@"; do
  CP=$(echo $C16 | tr ',' '\n' | head -$TH | paste -sd,)
  OMP_WAIT_POLICY=passive IDX2V7_PROF=1 taskset -c $CP $T c $X $E "" $TH 3 > /tmp/idx2bench/scal.txt 2>&1
  echo "$F k$K ${TH}t: $(grep 'v7 dec ms' /tmp/idx2bench/scal.txt | tail -1 | cut -c1-110) | $(tail -1 /tmp/idx2bench/scal.txt | grep -o '"dec_mbs":[0-9.]*')"
done
