#!/bin/bash
# Decoder bit-identity of a change that must not change the decodes (run on the bench host from a synced tree):
# dident12.sh <idx2App A> <idx2App B> (env FS fields, KS): files written by A decode to the same bytes with A and B:
# full, 2^3 and 2^(k-1) coarser tolerances, 8 and 16 threads, region (--first / --last), downsampled.
XA=$1; XB=$2
builtin cd "$(dirname "$0")" || exit 1
T=/tmp/idx2cpu/dident.$$; rm -rf $T; mkdir -p $T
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
    W=$T/w; rm -rf $W; mkdir -p $W
    $XA --encode "$P" --tolerance $TOL --out_dir $W/e --threads 8 > /dev/null || echo "ENC FAIL"
    D="$W/e/$N/$FL.idx2 --in_dir $W/e --out_dir $W"
    res=""
    for M in full c cc t8 t16 r d rt; do
      case $M in full) A="";; c) A="--tolerance $TC";; cc) A="--tolerance $TCC";; t8) A="--threads 8";;
                 t16) A="--threads 16";; r) A="--first $F0 $F1 $F2 --last $L0 $L1 $L2";;
                 d) A="--downsampling 1 1 1";; rt) A="--first $F0 $F1 $F2 --last $L0 $L1 $L2 --tolerance $TC --threads 8";;
      esac
      $XA --decode $D --out_file a.raw $A > /dev/null || echo "DEC FAIL A $M"
      $XB --decode $D --out_file b.raw $A > /dev/null || echo "DEC FAIL B $M"
      if cmp -s $W/a.raw $W/b.raw && [ -s $W/a.raw ]; then res="$res $M=same"; else res="$res $M=DIFF"; fail=1; fi
      rm -f $W/a.raw $W/b.raw
    done
    echo "$F k=$K$res"
  done
done
rm -rf $T
[ $fail = 0 ] && echo "DIDENT ALL OK" || echo "DIDENT FAILURES"
