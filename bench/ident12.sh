#!/bin/bash
# Encoder bit-identity of a speed change (run on the bench host): ident12.sh <idx2App A> <idx2App B>
# (env FS fields, KS) every encoded file of A == B, v1.2 (default) and v1.1 (--version 1 1), 1 and 8 threads;
# the .idx2 metadata is compared up to its statistics text (timings). See also dident12.sh (decoder).
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu || exit 1
A=$1; N=$2
T=/tmp/idx2cpu/ident; rm -rf $T; mkdir -p $T
ok=1
for F in ${FS:-nyx/temperature miranda/velocityx hurricane/TC scale/T}; do
  read P R <<< $(cd bench && python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  for K in ${KS:-6 12 20}; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    for V in "" "--version 1 1"; do
      for TH in 1 8; do
        rm -rf $T/a $T/b; mkdir -p $T/a $T/b
        $A --encode "$P" --tolerance $TOL --out_dir $T/a --threads $TH $V > /dev/null 2>&1
        $N --encode "$P" --tolerance $TOL --out_dir $T/b --threads $TH $V > /dev/null 2>&1
        # compare all data files (the .idx2 metadata ends with timing statistics: compare up to "(statistics")
        d=$(diff -rq -x '*.idx2' $T/a $T/b | wc -l)
        m=0
        for f in $(cd $T/a && find . -name '*.idx2'); do
          cmp -s <(sed '/statistics/,$d' $T/a/$f) <(sed '/statistics/,$d' $T/b/$f) || m=1
        done
        n=$(find $T/a -type f | wc -l)
        if [ $d = 0 ] && [ $m = 0 ] && [ $n -gt 1 ]; then r=same; else r=DIFF; ok=0; fi
        echo "$F k=$K ${V:-v12} t$TH files=$n $r"
      done
    done
  done
done
[ $ok = 1 ] && echo "IDENT ALL OK" || echo "IDENT FAILURES"
