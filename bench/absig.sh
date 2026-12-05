#!/bin/bash
# Significance coder A/B (run on the bench host): absig.sh <idx2App> [fields] [ks] (env: SIGS="0 1 2", CORES)
# Every variant must decode to the same data as sig-coder 0 (full, 2^3 / 2^(k-1) coarser tolerances, region,
# 8 threads); 8-thread encode == 1-thread encode; sizes.
X=$1
FIELDS=${2:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${3:-"6 12 20"}
SIGS=${SIGS:-"0 1"}
C=${CORES:-40-47}
T=/tmp/idx2cpu/absig; rm -rf $T; mkdir -p $T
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
    TCC=$(python3 -I -c "print(repr($R*2.0**-1))")
    W=$T/${N}${FL}$K; mkdir -p $W
    line="$F k=$K"
    for S in $SIGS; do
      E="IDX2_SIG_CODER=$S"
      env $E taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W/s$S --threads 1 > /dev/null || echo "ENC FAIL s$S"
      env $E taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W/s${S}t --threads 8 > /dev/null || echo "ENC FAIL s$S t8"
      same=$(diff -rq -x '*.idx2' $W/s$S/$N $W/s${S}t/$N > /dev/null && echo yes || echo NO)
      D="$W/s$S/$N/$FL.idx2 --in_dir $W/s$S --out_dir $W"
      taskset -c $C $X --decode $D --out_file s$S.raw > /dev/null || echo "DEC FAIL s$S"
      taskset -c $C $X --decode $D --out_file s${S}c.raw --tolerance $TC > /dev/null || echo "DEC FAIL s$S c"
      taskset -c $C $X --decode $D --out_file s${S}cc.raw --tolerance $TCC > /dev/null || echo "DEC FAIL s$S cc"
      taskset -c $C $X --decode $D --out_file s${S}p.raw --threads 8 > /dev/null || echo "DEC FAIL s$S p"
      taskset -c $C $X --decode $D --out_file s${S}r.raw --first $F0 $F1 $F2 --last $L0 $L1 $L2 > /dev/null || echo "DEC FAIL s$S r"
      res=$(python3 -I -c "
import numpy as np
d=[int(x) for x in '$DIMS'.split(',')]
ld=lambda f: np.fromfile('$W/'+f,'$DT')
ok=lambda x,y: 'yes' if x.size==y.size and np.array_equal(x,y) else 'NO'
a=ld('s0.raw'); b=ld('s$S.raw')
full=b.reshape(d[2],d[1],d[0])[$F2:$L2+1,$F1:$L1+1,$F0:$L0+1].ravel()
print('dec', ok(a,b), 'coarse', ok(ld('s0c.raw'),ld('s${S}c.raw')), ok(ld('s0cc.raw'),ld('s${S}cc.raw')), 'par', ok(b,ld('s${S}p.raw')), 'roi', ok(full,ld('s${S}r.raw')))")
      sz=$(du -sb $W/s$S/$N | cut -f1)
      line="$line | s$S $sz enc8=$same $res"
      case "$same $res" in *NO*) fail=1;; esac
    done
    echo "$line"
    rm -rf $W
  done
done
[ $fail = 0 ] && echo "ABSIG ALL OK" || echo "ABSIG FAILURES"
