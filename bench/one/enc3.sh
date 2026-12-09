#!/bin/bash
# one/enc3.sh <field:tol> <threads> [rounds]: encode speed (c, best of 3 per run) of ref, a copy of ref (null) and new,
# rotated per round, pinned; medians and ratios to ref
S=/home/scratch.duongh_ent/idx2bench
C=$1; TH=$2; N=${3:-24}
F=${C%%:*}; E=${C##*:}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/onecpu; mkdir -p $W
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
cp $S/one/ref/idx2V7Tool $W/refcopy
B0=$S/one/ref/idx2V7Tool; B1=$W/refcopy; B2=$S/srconecpu/build-gpucheck/Source/Applications/idx2V7Tool
export OMP_WAIT_POLICY=passive
uptime
read C1 C16 < <(bash $S/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
: > $W/e3_0.txt; : > $W/e3_1.txt; : > $W/e3_2.txt
for R in $(seq $N); do
  case $((R % 3)) in 0) O="0 1 2";; 1) O="1 2 0";; 2) O="2 0 1";; esac
  for I in $O; do
    eval X=\$B$I
    taskset -c $CPUS $X c $A $E "" $TH 3 >> $W/e3_$I.txt
  done
done
python3 -I - $W <<'PY'
import sys, json, statistics as st
W = sys.argv[1]
m = [st.median(json.loads(l)['enc_mbs'] for l in open('%s/e3_%d.txt' % (W, i)) if l.startswith('{')) for i in range(3)]
print('enc MB/s median: ref %.1f  ref copy %.1f (x%.3f)  new %.1f (x%.3f)' % (m[0], m[1], m[1] / m[0], m[2], m[2] / m[0]))
PY
