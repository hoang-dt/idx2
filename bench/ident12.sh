#!/bin/bash
# Encoder bit-identity of a change that must not change the files (run on the bench host from a synced tree):
# ident12.sh <idx2App A> <idx2App B> (env FS fields, KS, THS thread counts): every file written by A == B (data
# files, model.bin, .idx2 metadata), at 1, 8 and 16 threads. See also dident12.sh (decoder).
A=$1; N=$2
builtin cd "$(dirname "$0")" || exit 1
T=/tmp/idx2cpu/ident.$$; rm -rf $T; mkdir -p $T
ok=1
for F in ${FS:-nyx/temperature miranda/velocityx hurricane/TC scale/T}; do
  read P R <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  for K in ${KS:-6 12 20}; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    for TH in ${THS:-1 8 16}; do
      rm -rf $T/a $T/b; mkdir -p $T/a $T/b
      $A --encode "$P" --tolerance $TOL --out_dir $T/a --threads $TH > /dev/null 2>&1
      $N --encode "$P" --tolerance $TOL --out_dir $T/b --threads $TH > /dev/null 2>&1
      d=$(diff -rq $T/a $T/b | wc -l) # every file: the data files, model.bin and the .idx2 metadata
      n=$(find $T/a -type f | wc -l)
      if [ $d = 0 ] && [ $n -gt 1 ]; then r=same; else r=DIFF; ok=0; fi
      echo "$F k=$K t$TH files=$n $r"
    done
  done
done
rm -rf $T
[ $ok = 1 ] && echo "IDENT ALL OK" || echo "IDENT FAILURES"
