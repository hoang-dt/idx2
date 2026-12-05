#!/bin/bash
# v1.1 files written by the baseline binary decode identically with the new binary (full, coarser, region,
# parallel): v11compat.sh <idx2App new> <idx2App baseline> [fields] [ks]
X=$1; XB=$2
FIELDS=${3:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${4:-"6 12 16 20"}
C=${CORES:-40-47}
T=/tmp/idx2cpu/v11c; rm -rf $T; mkdir -p $T
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu/bench || exit 1
fail=0
for F in $FIELDS; do
  read P R DT DIMS <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())), t, '%d,%d,%d' % d)")
  N=$(basename "$P" | cut -d- -f1); FL=$(basename "$P" | cut -d- -f2)
  read F0 F1 F2 L0 L1 L2 <<< $(python3 -I -c "
d=[int(x) for x in '$DIMS'.split(',')]; print(*[x//3 for x in d], *[2*x//3 for x in d])")
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    TC=$(python3 -I -c "print(repr($R*2.0**-($K-3)))")
    W=$T/w; rm -rf $W; mkdir -p $W
    taskset -c $C $XB --encode "$P" --tolerance $TOL --out_dir $W/e --threads 1 > /dev/null
    D="$W/e/$N/$FL.idx2 --in_dir $W/e --out_dir $W"
    res=""
    for V in "full:" "coarse:--tolerance $TC" "roi:--first $F0 $F1 $F2 --last $L0 $L1 $L2" "par:--threads 8"; do
      tag=${V%%:*}; args=${V#*:}
      taskset -c $C $XB --decode $D --out_file b.raw $args > /dev/null || echo "BASE DEC FAIL $tag"
      taskset -c $C $X --decode $D --out_file n.raw $args > /dev/null || echo "NEW DEC FAIL $tag"
      if cmp -s $W/b.raw $W/n.raw; then res="$res $tag=yes"; else res="$res $tag=NO"; fail=1; fi
    done
    echo "$F k=$K$res"
  done
done
[ $fail = 0 ] && echo "V11COMPAT ALL OK" || echo "V11COMPAT FAILURES"
