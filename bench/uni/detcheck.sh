#!/bin/bash
# Determinism: a tool's stream at 1 thread vs N threads (several runs): detcheck.sh <tool> [threads] [runs] (env KS, FIELDS)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; B=$1; TH=${2:-16}; NR=${3:-3}
KS=${KS:-"6 12 20"}
T=/tmp/idx2uni/det$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m}; do
  eval X=\$F_$F
  set -- $X; FILE=$1; NX=$2; NY=$3; NZ=$4; TY=$5
  for K in $KS; do
    EB=$(python3 -I -c "print(repr(2.0**-$K))")
    $B c "$FILE" $NX $NY $NZ $TY $EB $T/r1.bin 1 1 > /dev/null
    R="$F k$K:"
    for r in $(seq $NR); do
      $B c "$FILE" $NX $NY $NZ $TY $EB $T/rn.bin $TH 1 > /dev/null
      if cmp -s $T/r1.bin $T/rn.bin; then R="$R same"; else R="$R DIFF@$(cmp $T/r1.bin $T/rn.bin | awk '{print $5}')"; fi
    done
    echo "$R"
  done
done
rm -rf $T
