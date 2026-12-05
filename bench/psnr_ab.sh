#!/bin/bash
# PSNR / size / time per variant: psnr_ab.sh <idx2App> "<tag>:<env assignments, comma separated>" ...
# (env FIELDS, KS, CORE). Decode uses the same environment as the encode.
X=$1; shift
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${KS:-"12 15 18 21"}
CORE=${CORE:-40}
T=/tmp/idx2cpu/psnr$$; rm -rf $T; mkdir -p $T
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu/bench || exit 1
for F in $FIELDS; do
  read P R DT <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())), t)")
  N=$(basename "$P" | cut -d- -f1); FL=$(basename "$P" | cut -d- -f2)
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    line="$F k=$K"
    for V in "$@"; do
      tag=${V%%:*}; ev=${V#*:}; ev=${ev//,/ }
      rm -rf $T/e $T/d.raw; mkdir -p $T/e
      t0=$(date +%s.%N)
      env $ev taskset -c $CORE $X --encode "$P" --tolerance $TOL --out_dir $T/e --threads 1 > /dev/null || echo "ENC FAIL $tag"
      t1=$(date +%s.%N)
      env $ev taskset -c $CORE $X --decode $T/e/$N/$FL.idx2 --in_dir $T/e --out_dir $T --out_file d.raw > /dev/null || echo "DEC FAIL $tag"
      t2=$(date +%s.%N)
      sz=$(du -sb $T/e/$N | cut -f1)
      ps=$(python3 -I -c "
import numpy as np
a=np.fromfile('$P','$DT').astype(float); b=np.fromfile('$T/d.raw','$DT').astype(float)
d=a-b; print('%.3f' % (20*np.log10((a.max()-a.min())/np.sqrt(np.mean(d*d)))))")
      line="$line | $tag $ps dB $sz B enc $(python3 -I -c "print('%.2f' % ($t1-$t0))") dec $(python3 -I -c "print('%.2f' % ($t2-$t1))")"
    done
    echo "$line"
  done
done
rm -rf $T
