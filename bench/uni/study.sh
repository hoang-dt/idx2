#!/bin/bash
# Significance-coding study (IDX2_UNI_STUDY, see Source/Core/idx2UniStudy.inc): study.sh <idx2App> <out dir>
# (the idx2App must be built with -DCMAKE_CXX_FLAGS=-DIDX2_UNI_STUDY: the study hook is not in default builds)
# env FIELDS, KS. One thread. Per (field, k): <out>/<name>_k<k>.txt (scheme costs) + the v1.2 size line.
X=$1; O=$2; mkdir -p $O
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
KS=${KS:-"6 9 12 16 20"}
T=/tmp/idx2uni/study$$; rm -rf $T; mkdir -p $T
builtin cd /home/scratch.duongh_ent/idx2bench/srcuni/bench || exit 1
for F in $FIELDS; do
  read P R <<< $(python3 -I -c "
import sys; sys.path.insert(0, '.'); import bench, numpy as np
p, d, t = bench.stage('$F'); a = np.fromfile(p, dtype=t)
print(p, repr(float(a.max()) - float(a.min())))")
  N=$(basename "$P" | cut -d- -f1)
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($R*2.0**-$K))")
    rm -rf $T/e; mkdir -p $T/e
    Y=$O/${N}_$(basename $F)_k$K.txt
    IDX2_UNI_STUDY=$Y $X --encode "$P" --tolerance $TOL --out_dir $T/e --threads 1 > /dev/null || echo "ENC FAIL $F $K"
    echo "v12bytes $(du -sb $T/e/$N | cut -f1) model $(stat -c %s $(find $T/e -name model.bin | head -1))" >> $Y
    echo "$F k=$K done"
  done
done
rm -rf $T
