#!/bin/bash
# hdec.sh <tool> <field> <k> <threads> [annot symbol substring] [env...]: perf record of decode only (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; TH=$4; S=$5; shift 5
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
W=/tmp/idx2bench/hdec; mkdir -p $W
env "$@" OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s.bin $TH 1 > /dev/null 2>&1
P=/tmp/idx2bench/perf.data
for R in 1 2 3; do env "$@" OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s.bin $W/o.raw $TH; done
env "$@" OMP_WAIT_POLICY=passive perf record -q -o $P taskset -c $CPUS $T d $W/s.bin $W/o.raw $TH > /dev/null 2>&1
perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep -v "^$" | head -${TOPN:-10} | cut -c1-150
[ -n "$S" ] && [ "$S" != "-" ] && bash $B/fast/hannot.sh "$S" ${MINP:-0.4} | cut -c1-150
