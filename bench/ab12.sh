#!/bin/bash
# v1.2 container checks (run on the bench host): ab12.sh <idx2App new> <idx2App baseline (v1.1)> [fields] [ks]
# - the new binary with --version 1 1 writes the same files as the baseline
# - v1.2 decodes (serial, 8 threads, coarser tolerance, region) equal the v1.1 decodes
# - v1.2 encode with 8 threads == 1 thread
# - sizes v1.1 vs v1.2
X=$1; XB=$2
FIELDS=${3:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${4:-"6 12 20"}
C=${CORES:-40-47}
T=/tmp/idx2cpu/ab12; rm -rf $T; mkdir -p $T
B=/home/scratch.duongh_ent/idx2bench
builtin cd $B/srccpu/bench || exit 1
fail=0
for F in $FIELDS; do
  read P R DT DIMS <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())), t, '%d,%d,%d' % d)")
  N=$(basename "$P" | cut -d- -f1); FL=$(basename "$P" | cut -d- -f2)
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    TC=$(python3 -I -c "print(repr($R*2.0**-($K-3)))")
    TCC=$(python3 -I -c "print(repr($R*2.0**-1))")
    W=$T/${N}${FL}$K; mkdir -p $W
    taskset -c $C $XB --encode "$P" --tolerance $TOL --out_dir $W/base --threads 1 > /dev/null
    taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W/v11 --threads 1 --version 1 1 > /dev/null
    taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W/v12 --threads 1 > /dev/null
    taskset -c $C $X --encode "$P" --tolerance $TOL --out_dir $W/v12t --threads 8 > /dev/null
    s11=$(du -sb $W/v11/$N | cut -f1); s12=$(du -sb $W/v12/$N | cut -f1)
    same11=$(diff -rq -x '*.idx2' $W/base/$N $W/v11/$N > /dev/null && echo yes || echo NO)
    same12t=$(diff -rq -x '*.idx2' $W/v12/$N $W/v12t/$N > /dev/null && echo yes || echo NO)
    for V in v11 v12; do
      taskset -c $C $X --decode $W/$V/$N/$FL.idx2 --in_dir $W/$V --out_dir $W --out_file $V.raw > /dev/null || echo "DECODE FAIL $V"
      # progressive precision: decode tolerances 2^3 and 2^(K-1) times coarser (the second: only the top planes)
      taskset -c $C $X --decode $W/$V/$N/$FL.idx2 --in_dir $W/$V --out_dir $W --out_file ${V}c.raw --tolerance $TC > /dev/null || echo "DECODE FAIL $V coarse"
      taskset -c $C $X --decode $W/$V/$N/$FL.idx2 --in_dir $W/$V --out_dir $W --out_file ${V}cc.raw --tolerance $TCC > /dev/null || echo "DECODE FAIL $V coarser"
    done
    taskset -c $C $X --decode $W/v12/$N/$FL.idx2 --in_dir $W/v12 --out_dir $W --out_file v12p.raw --threads 8 > /dev/null || echo "DECODE FAIL v12 par"
    # region: a box in the middle third of each axis
    read F0 F1 F2 L0 L1 L2 <<< $(python3 -I -c "
d=[int(x) for x in '$DIMS'.split(',')]; print(*[x//3 for x in d], *[2*x//3 for x in d])")
    taskset -c $C $X --decode $W/v12/$N/$FL.idx2 --in_dir $W/v12 --out_dir $W --out_file roi.raw --first $F0 $F1 $F2 --last $L0 $L1 $L2 > /dev/null || echo "DECODE FAIL roi"
    taskset -c $C $X --decode $W/v12/$N/$FL.idx2 --in_dir $W/v12 --out_dir $W --out_file roip.raw --first $F0 $F1 $F2 --last $L0 $L1 $L2 --threads 8 > /dev/null || echo "DECODE FAIL roi par"
    res=$(python3 -I -c "
import numpy as np
d=[int(x) for x in '$DIMS'.split(',')]
a=np.fromfile('$W/v11.raw','$DT'); b=np.fromfile('$W/v12.raw','$DT'); p=np.fromfile('$W/v12p.raw','$DT')
ac=np.fromfile('$W/v11c.raw','$DT'); bc=np.fromfile('$W/v12c.raw','$DT')
acc=np.fromfile('$W/v11cc.raw','$DT'); bcc=np.fromfile('$W/v12cc.raw','$DT')
full=b.reshape(d[2],d[1],d[0])[$F2:$L2+1,$F1:$L1+1,$F0:$L0+1].ravel()
r=np.fromfile('$W/roi.raw','$DT'); rp=np.fromfile('$W/roip.raw','$DT')
ok=lambda x,y: 'yes' if x.size==y.size and np.array_equal(x,y) else 'NO'
print('dec', ok(a,b), 'par', ok(b,p), 'coarse', ok(ac,bc), ok(acc,bcc), 'roi', ok(full,r), 'roipar', ok(r,rp))")
    echo "$F k=$K v11=$s11 v12=$s12 ($(python3 -I -c "print('%+.2f%%' % (100*($s12/$s11-1)))")) same_v11_files=$same11 enc8==enc1=$same12t $res"
    case "$same11 $same12t $res" in *NO*) fail=1;; esac
    rm -rf $W
  done
done
[ $fail = 0 ] && echo "AB12 ALL OK" || echo "AB12 FAILURES"
