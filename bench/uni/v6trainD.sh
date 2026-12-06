#!/bin/bash
# Training dumps for the default model of symbol set D: every field of the full set except the evaluation fields,
# k = 6..24 step 3, the CPU v6 encoder with IDX2V6_DSET=1 IDX2V6_HIST (u32 histogram by compact key per encode).
# Usage: v6trainD.sh <idx2V6Tool> <out dir> [cores a-b]   (then bench/uni/v6priord.py <out dir> <.cpp>)
X=$1; O=$2; CORES=${3:-32-47}
EVAL="miranda/velocityx hurricane/TC nyx/temperature scale/T"
B=/home/scratch.duongh_ent/idx2bench
mkdir -p $O
builtin cd $B/srcuni/bench || exit 1
FIELDS=$(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench
ev = set('$EVAL'.split())
print(' '.join(k for k in bench.FIELDS if k not in ev and not k.startswith('qmcpack')))")
for F in $FIELDS; do python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench; bench.stage('$F')"; done
jobs=$O/jobs.txt; : > $jobs
for F in $FIELDS; do for K in 6 9 12 15 18 21 24; do echo "$F $K" >> $jobs; done; done
run_one() {
  F=$1; K=$2; C=$3
  N=$(echo $F | tr / _)
  [ -f $O/${N}_$K.hist ] && return
  read P NX NY NZ TY <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench
p, d, t = bench.stage('$F'); print(p, d[0], d[1], d[2], 'f32' if t == 'float32' else 'f64')")
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  rm -f $O/${N}_$K.tmp
  IDX2V6_DSET=1 IDX2V6_HIST=$O/${N}_$K.tmp taskset -c $C $X c "$P" $NX $NY $NZ $TY $E "" 1 1 > /dev/null 2>&1 && mv $O/${N}_$K.tmp $O/${N}_$K.hist
}
export -f run_one; export O X B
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
ls $O/*.hist | wc -l
echo done > $O/DONE
