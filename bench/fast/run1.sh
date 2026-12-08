#!/bin/bash
# run1.sh <tool> <field> <k> <threads> [env...]: one v7 tool run with profile lines (all), best of 3
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; TH=$4; shift 4
D=/tmp/idx2bench/data
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
E=$(python3 -I -c "print(repr(2.0**-$K))")
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
env "$@" OMP_WAIT_POLICY=passive IDX2V7_PROF=1 taskset -c $CPUS $T c $X $E "" $TH 3 2>&1 | tail -${TAILN:-8}
