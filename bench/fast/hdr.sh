#!/bin/bash
# hdr.sh <tool> <field> <k> <threads> [reps]: perf record of repeated decodes (dr), top symbols (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; TH=$4; RP=${5:-10}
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
OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s.bin $TH 1 > /dev/null 2>&1
P=/tmp/idx2bench/perf.data
OMP_WAIT_POLICY=passive perf record -q -o $P taskset -c $CPUS $T dr $W/s.bin $TH $RP 2>&1 | tail -1
perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep -v "^$" | head -${TOPN:-25} | cut -c1-160
