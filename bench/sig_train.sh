#!/bin/bash
# Mask counts for training the default significance model: every field of the full set except the evaluation
# fields, k = 6..24 step 3, all bricks counted (IDX2_SIG_SAMPLE=0). Usage: sig_train.sh <idx2App> <out dir> [cores]
X=$1; O=$2; CORES=${3:-40-47}
EVAL="miranda/velocityx hurricane/TC nyx/temperature scale/T"
B=/home/scratch.duongh_ent/idx2bench
mkdir -p $O
builtin cd $B/srccpu/bench || exit 1
FIELDS=$(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench
ev = set('$EVAL'.split())
print(' '.join(k for k in bench.FIELDS if k not in ev and not k.startswith('qmcpack')))")
for F in $FIELDS; do # stage serially first (parallel jobs would race on the copies)
  python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench; bench.stage('$F')"
done
jobs=$O/jobs.txt; : > $jobs
for F in $FIELDS; do
  for K in 6 9 12 15 18 21 24; do
    echo "$F $K" >> $jobs
  done
done
run_one() {
  F=$1; K=$2; C=$3
  N=$(echo $F | tr / _)
  [ -f $O/${N}_$K.cnt ] && return
  read P R <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
  W=/tmp/idx2cpu/train/$N$K; rm -rf $W; mkdir -p $W
  IDX2_SIG_DUMP=$O/${N}_$K.cnt IDX2_SIG_SAMPLE=0 taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W --threads 1 > /dev/null 2>&1
  rm -rf $W
}
export -f run_one; export O X B
# one job per core of the set
NC=$(python3 -I -c "
a,b='$CORES'.split('-'); print(int(b)-int(a)+1)")
C0=${CORES%-*}
i=0
while read F K; do
  C=$((C0 + i % NC))
  run_one $F $K $C &
  i=$((i + 1))
  if [ $((i % NC)) = 0 ]; then wait; fi
done < $jobs
wait
echo done > $O/DONE
