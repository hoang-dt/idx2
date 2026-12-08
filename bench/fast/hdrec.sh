#!/bin/bash
# hdrec.sh <tool> <field> <k> [reps]: perf record of repeated decodes (dr) on homer + inline-attributed lines
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3
D=/tmp/idx2bench/data
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
E=$(python3 -I -c "print(repr(2.0**-$K))")
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
W=/tmp/idx2bench/hdrec; mkdir -p $W
OMP_WAIT_POLICY=passive taskset -c $C1 $T c $X $E $W/s.bin 1 1 > /dev/null 2>&1
OMP_WAIT_POLICY=passive perf record -q -o /tmp/idx2bench/perf.data taskset -c $C1 $T dr $W/s.bin 1 8 > /dev/null 2>&1
python3 -I $B/fast/hinline.py $T /tmp/idx2bench/perf.data idx2V7 | head -${4:-400}
