#!/bin/bash
# idx2App progressive on (v1.2) vs off (stream v6), whole-process wall times, same binary + I/O path:
# appspeed.sh <idx2App> [<idx2App for v1.2>] (env KS "6 12 20", FIELDS "h m n s", TH "1 16", REPS 3)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; AP=$1; AP12=${2:-$1}; R=${REPS:-3}
KS=${KS:-"6 12 20"}
T=/tmp/idx2uni/as$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw f32"
best() { python3 -I -c "import sys; print('%.4f' % min(map(float, sys.argv[1:])))" "$@"; }
run() { # <tag> <app> <extra enc args> -> globals E D B (best times, bytes)
  local TG=$1 X=$2 EX=$3; local EE=() DD=()
  for r in $(seq $R); do
    rm -rf $T/$TG; mkdir -p $T/$TG
    t0=$(date +%s.%N)
    taskset -c $CS $X --encode "$FILE" --tolerance $TOL --out_dir $T/$TG --threads $TH $EX > /dev/null 2>&1
    t1=$(date +%s.%N)
    taskset -c $CS $X --decode $T/$TG/$N/$FL.idx2 --in_dir $T/$TG --out_dir $T/$TG --out_file d.raw --threads $TH > /dev/null 2>&1
    t2=$(date +%s.%N)
    EE+=($(python3 -I -c "print($t1-$t0)")); DD+=($(python3 -I -c "print($t2-$t1)"))
  done
  E=$(best ${EE[@]}); D=$(best ${DD[@]}); B=$(du -sb $T/$TG/$N | cut -f1)
  P=$($S/bin/idx2V6Tool-p10 cmp "$FILE" $T/$TG/d.raw $TY | awk '{print $(NF-1)}')
}
for TH in ${TH:-1 16}; do
  CS=$([ $TH = 1 ] && echo 33 || echo 32-$((32 + TH - 1)))
  for F in ${FIELDS:-h m n s}; do
    eval A=\$F_$F
    set -- $A; FILE=$1; TY=$2
    N=$(basename "$FILE" | cut -d- -f1); FL=$(basename "$FILE" | cut -d- -f2)
    RG=$(python3 -I -c "import numpy as np; a=np.fromfile('$FILE', dtype=np.float64 if '$TY'=='f64' else np.float32); print(repr(float(a.max())-float(a.min())))")
    for K in $KS; do
      TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))")
      run on $AP12 ""; E1=$E; D1=$D; B1=$B; P1=$P
      run off $AP "--progressive 0"; E0=$E; D0=$D; B0=$B; P0=$P
      python3 -I -c "
E1, D1, B1, E0, D0, B0 = $E1, $D1, $B1, $E0, $D0, $B0
print('%s k%s t%s | on (v1.2) bytes %d psnr %s enc %.3f dec %.3f | off (v6) bytes %d (%+.2f%%) psnr %s enc %.3f dec %.3f | off/on speed enc %.2fx dec %.2fx' % (
  '$F', '$K', '$TH', B1, '$P1', E1, D1, B0, 100 * (B0 / B1 - 1), '$P0', E0, D0, E1 / E0, D1 / D0))"
    done
  done
done
rm -rf $T
