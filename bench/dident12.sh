#!/bin/bash
# Decoder bit-identity of a speed change (run on the bench host): dident12.sh <idx2App A> <idx2App B>
# (env FS fields, KS) files written by A (v1.2 and v1.1) decode to the same bytes with A and B: full, 2^3 and
# 2^(k-1) coarser tolerances, 8 threads, region.
B=/home/scratch.duongh_ent/idx2bench
XA=$1; XB=$2
T=/tmp/idx2cpu/dident; rm -rf $T; mkdir -p $T
builtin cd $B/srccpu/bench || exit 1
fail=0
for F in ${FS:-hurricane/TC miranda/velocityx nyx/temperature scale/T}; do
  read P R DT DIMS <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())), t, '%d,%d,%d' % d)")
  N=$(basename "$P" | cut -d- -f1); FL=$(basename "$P" | cut -d- -f2)
  read F0 F1 F2 L0 L1 L2 <<< $(python3 -I -c "
d=[int(x) for x in '$DIMS'.split(',')]; print(*[x//3 for x in d], *[2*x//3 for x in d])")
  for K in ${KS:-6 12 20}; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    TC=$(python3 -I -c "print(repr($R*2.0**-($K-3)))")
    TCC=$(python3 -I -c "print(repr($R*2.0**-1))")
    for V in v12 v11; do
      W=$T/w; rm -rf $W; mkdir -p $W
      VA=""; [ $V = v11 ] && VA="--version 1 1"
      $XA --encode "$P" --tolerance $TOL --out_dir $W/e --threads 8 $VA > /dev/null || echo "ENC FAIL"
      D="$W/e/$N/$FL.idx2 --in_dir $W/e --out_dir $W"
      res=""
      for M in full c cc p r; do
        case $M in full) A="";; c) A="--tolerance $TC";; cc) A="--tolerance $TCC";; p) A="--threads 8";;
                    r) A="--first $F0 $F1 $F2 --last $L0 $L1 $L2";; esac
        $XA --decode $D --out_file a.raw $A > /dev/null || echo "DEC FAIL A $M"
        $XB --decode $D --out_file b.raw $A > /dev/null || echo "DEC FAIL B $M"
        if cmp -s $W/a.raw $W/b.raw && [ -s $W/a.raw ]; then res="$res $M=same"; else res="$res $M=DIFF"; fail=1; fi
      done
      echo "$F k=$K $V$res"
    done
  done
done
[ $fail = 0 ] && echo "DIDENT ALL OK" || echo "DIDENT FAILURES"
