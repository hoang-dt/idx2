#!/bin/bash
# 1-thread encode/decode time A/B: abtime.sh "<tag>:<binary>:<extra args>" ... (env FIELDS, KS, CORE, REPS)
# prints best-of-REPS seconds per (field, k, variant), variants interleaved per repetition
FIELDS=${FIELDS:-"miranda/velocityx nyx/temperature"}
KS=${KS:-"8 14 20"}
CORE=${CORE:-33}
REPS=${REPS:-3}
T=/tmp/idx2cpu/abtime; rm -rf $T; mkdir -p $T
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu/bench || exit 1
for F in $FIELDS; do
  read P R <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  N=$(basename "$P" | cut -d- -f1); FL=$(basename "$P" | cut -d- -f2)
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    declare -A BE BD SZ
    for r in $(seq $REPS); do
      for V in "$@"; do
        tag=${V%%:*}; rest=${V#*:}; X=${rest%%:*}; EX=${rest#*:}
        W=$T/$tag; rm -rf $W; mkdir -p $W
        t0=$(date +%s.%N)
        taskset -c $CORE $X --encode "$P" --tolerance $TOL --out_dir $W --threads 1 $EX > /dev/null
        t1=$(date +%s.%N)
        taskset -c $CORE $X --decode $W/$N/$FL.idx2 --in_dir $W --out_dir $W --out_file d.raw > /dev/null
        t2=$(date +%s.%N)
        e=$(python3 -I -c "print('%.4f' % ($t1-$t0))"); d=$(python3 -I -c "print('%.4f' % ($t2-$t1))")
        [ -z "${BE[$tag]}" ] || e=$(python3 -I -c "print(min($e, ${BE[$tag]}))")
        [ -z "${BD[$tag]}" ] || d=$(python3 -I -c "print(min($d, ${BD[$tag]}))")
        BE[$tag]=$e; BD[$tag]=$d; SZ[$tag]=$(du -sb $W/$N | cut -f1)
      done
    done
    for V in "$@"; do tag=${V%%:*}; echo "$F k=$K $tag enc ${BE[$tag]} dec ${BD[$tag]} bytes ${SZ[$tag]}"; done
    unset BE BD SZ
  done
done
