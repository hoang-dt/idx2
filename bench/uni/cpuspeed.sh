#!/bin/bash
# CPU speed, v1.2 (idx2App) vs v6 (idx2V6Tool e / d), both whole-process wall times with file I/O: cpuspeed.sh <idx2App> <idx2V6Tool>
# env KS ("6 12 20"), FIELDS (h m n s), TH (thread counts, "1 16"), REPS (3), CORES (taskset list for TH threads)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; AP=$1; CT=$2; R=${REPS:-3}
KS=${KS:-"6 12 20"}
T=/tmp/idx2uni/cs$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
best() { python3 -I -c "import sys; print('%.4f' % min(map(float, sys.argv[1:])))" "$@"; }
for TH in ${TH:-1 16}; do
  CS=$([ $TH = 1 ] && echo 33 || echo 32-$((32 + TH - 1)))
  for F in ${FIELDS:-h m n s}; do
    eval A=\$F_$F
    set -- $A; FILE=$1; NX=$2; NY=$3; NZ=$4; TY=$5
    N=$(basename "$FILE" | cut -d- -f1); FL=$(basename "$FILE" | cut -d- -f2)
    RG=$(python3 -I -c "import numpy as np; a=np.fromfile('$FILE', dtype=np.float64 if '$TY'=='f64' else np.float32); print(repr(float(a.max())-float(a.min())))")
    for K in $KS; do
      TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))"); EB=$(python3 -I -c "print(repr(2.0**-$K))")
      E1=(); D1=()
      for r in $(seq $R); do
        rm -rf $T/w; mkdir -p $T/w
        t0=$(date +%s.%N)
        taskset -c $CS $AP --encode "$FILE" --tolerance $TOL --out_dir $T/w --threads $TH > /dev/null 2>&1
        t1=$(date +%s.%N)
        taskset -c $CS $AP --decode $T/w/$N/$FL.idx2 --in_dir $T/w --out_dir $T/w --out_file d.raw --threads $TH > /dev/null 2>&1
        t2=$(date +%s.%N)
        E1+=($(python3 -I -c "print($t1-$t0)")); D1+=($(python3 -I -c "print($t2-$t1)"))
      done
      SZ=$(du -sb $T/w/$N | cut -f1)
      E6=(); D6=()
      for r in $(seq $R); do
        rm -f $T/v6.bin $T/v6.raw
        t0=$(date +%s.%N)
        taskset -c $CS $CT e "$FILE" $NX $NY $NZ $TY $TOL $T/v6.bin $TH
        t1=$(date +%s.%N)
        rm -f $T/v6.raw
        t1=$(date +%s.%N)
        taskset -c $CS $CT d $T/v6.bin $T/v6.raw $TH > /dev/null
        t2=$(date +%s.%N)
        E6+=($(python3 -I -c "print($t1-$t0)")); D6+=($(python3 -I -c "print($t2-$t1)"))
      done
      V=$($CT cmp "$FILE" $T/v6.raw $TY | awk '{print $NF == "dB" ? $(NF-1) : $NF}')
      python3 -I - $F $K $TH $SZ $(best ${E1[@]}) $(best ${D1[@]}) $(stat -c %s $T/v6.bin) "$V" $(best ${E6[@]}) $(best ${D6[@]}) <<'PY'
import sys
F, K, TH, SZ, E1, D1, B6, P6, E6, D6 = sys.argv[1:11]
SZ, E1, D1, B6, E6, D6 = int(SZ), float(E1), float(D1), int(B6), float(E6), float(D6)
print('%s k%s t%s | v1.2 bytes %d enc %.3f dec %.3f | v6 bytes %d (%+.2f%%) psnr %s enc %.3f dec %.3f | v6/v1.2 speed enc %.2fx dec %.2fx' % (
    F, K, TH, SZ, E1, D1, B6, 100 * (B6 / SZ - 1), P6, E6, D6, E1 / E6, D1 / D6))
PY
    done
  done
done
rm -rf $T
