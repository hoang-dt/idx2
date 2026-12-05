#!/bin/bash
# Encoded sizes (data files, incl. model.bin) for several variants: sizes.sh <idx2App> "<tag>:<env assignments>" ...
# (env FIELDS, KS, CORES). Variants run with "env <assignments> idx2App --encode ..." (assignments separated by commas).
X=$1; shift
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${KS:-"6 12 20"}
C=${CORES:-40-47}
T=/tmp/idx2cpu/sizes$$; rm -rf $T; mkdir -p $T
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu/bench || exit 1
for F in $FIELDS; do
  read P R <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  N=$(basename "$P" | cut -d- -f1)
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    line="$F k=$K"
    base=""
    for V in "$@"; do
      tag=${V%%:*}; ev=${V#*:}; ev=${ev//,/ }
      rm -rf $T/e; mkdir -p $T/e
      env $ev taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $T/e --threads 8 > /dev/null || echo "ENC FAIL $tag"
      sz=$(du -sb $T/e/$N | cut -f1)
      [ -z "$base" ] && base=$sz
      line="$line | $tag $sz ($(python3 -I -c "print('%+.2f%%' % (100*($sz/$base-1)))"))"
    done
    echo "$line"
  done
done
rm -rf $T
