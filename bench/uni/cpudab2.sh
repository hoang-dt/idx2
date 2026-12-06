#!/bin/bash
# Two CPU v6 tool builds on symbol set D (the default): identical streams and decodes, then interleaved timing.
# cpudab2.sh <toolA> <toolB> [ks] [fields] [threads] [rounds] [first core]
# Prints per point: stream SAME/DIFF, decode SAME/DIFF, best-of (rounds x 3 reps) enc / dec seconds of A and B, B/A.
# env ENVA / ENVB: extra env for A / B (e.g. ENVA=IDX2V6_DSET=0: A on the masks; then streams differ: only times);
# CPUS: a taskset cpu list (default first core .. + threads - 1).
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1; B=$2; KS=${3:-"12 16 20"}
FL=${4:-"hurricane miranda nyx scale"}; TH=${5:-1}; RD=${6:-2}; CORE=${7:-20}
T=/tmp/idx2uni/dab2$$; mkdir -p $T
CPUS=${CPUS:-$CORE-$((CORE + TH - 1))}
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    env $ENVA $A c $X $E $T/a.bin $TH 1 > /dev/null 2>&1; env $ENVB $B c $X $E $T/b.bin $TH 1 > /dev/null 2>&1
    $A d $T/b.bin $T/ab.raw $TH > /dev/null 2>&1; $B d $T/b.bin $T/bb.raw $TH > /dev/null 2>&1
    SS=$(cmp -s $T/a.bin $T/b.bin && echo SAME || echo DIFF); SD=$(cmp -s $T/ab.raw $T/bb.raw && echo SAME || echo DIFF)
    rm -f $T/*.raw
    RS=""
    for R in $(seq $RD); do
      if [ $((R % 2)) = 1 ]; then O="A B"; else O="B A"; fi
      for W in $O; do
        if [ $W = A ]; then J=$(env $ENVA taskset -c $CPUS $A c $X $E "" $TH 3 2>/dev/null); else J=$(env $ENVB taskset -c $CPUS $B c $X $E "" $TH 3 2>/dev/null); fi
        RS="$RS $W $(echo $J | grep -o '"enc_s":[0-9.]*\|"dec_s":[0-9.]*' | cut -d: -f2 | paste -sd' ')"
      done
    done
    python3 -I - $F $K $SS $SD $RS <<'PY'
import sys
f, k, ss, sd = sys.argv[1:5]; r = sys.argv[5:]
t = {'A': [9e9, 9e9], 'B': [9e9, 9e9]}
for i in range(0, len(r), 3):
    w = r[i]; t[w][0] = min(t[w][0], float(r[i + 1])); t[w][1] = min(t[w][1], float(r[i + 2]))
a, b = t['A'], t['B']
print('%-9s k%-2s stream %s dec %s | enc %.3f -> %.3f (%.3f) dec %.3f -> %.3f (%.3f)' % (f, k, ss, sd, a[0], b[0], b[0] / a[0], a[1], b[1], b[1] / a[1]))
PY
  done
done
rm -rf $T
