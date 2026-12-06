#!/bin/bash
# CPU v6 symbol sets: masks (IDX2V6_DSET=0) vs set D (1), one tool: cpudab.sh <idx2V6Tool> [ks] [fields] [threads] [core]
# best of 3 encode / decode (the tool's reps), interleaved, plus the encoder / decoder stage profile (IDX2V6_PROF=1).
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; X=$1; KS=${2:-"12 20"}; FL=${3:-"nyx scale"}
TH=${4:-1}; CORE=${5:-20}
for F in $FL; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    for V in 0 1 0 1; do
      R=$(IDX2V6_DSET=$V taskset -c $CORE-$((CORE + TH - 1)) $X c $A $E "" $TH 3 2>/dev/null)
      echo "$F k$K set$V $(echo $R | grep -o '"bytes":[0-9]*\|"enc_s":[0-9.]*\|"dec_s":[0-9.]*' | paste -sd' ')"
    done
    for V in 0 1; do
      echo "$F k$K set$V prof: $(IDX2V6_PROF=1 IDX2V6_DSET=$V taskset -c $CORE-$((CORE + TH - 1)) $X c $A $E "" $TH 1 2>&1 | grep -E "^v6 (enc|dec)" | tr '\n' ' ')"
    done
  done
done
