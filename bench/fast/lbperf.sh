#!/bin/bash
# lbperf.sh <tool> <nx> <ny> <nz> [annot symbol substring]: perf record of the lifting bench (1 thread) on homer
B=/home/scratch.duongh_ent/idx2bench
T=$1; NX=$2; NY=$3; NZ=$4; S=$5
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
P=/tmp/idx2bench/perf.data
OMP_WAIT_POLICY=passive perf record -q -o $P taskset -c $C1 $T lift $NX $NY $NZ f32 ${REPS:-3} 1 > /dev/null 2>&1
perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep -v "^$" | head -${TOPN:-12} | cut -c1-140
[ -n "$S" ] && bash $B/fast/hannot.sh "$S" ${MINP:-0.8} | cut -c1-140
