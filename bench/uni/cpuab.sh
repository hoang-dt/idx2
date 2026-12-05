#!/bin/bash
# Two CPU v6 tool builds: identical streams and decodes; stage profiles. cpuab.sh <toolA> <toolB> (env KS, FIELDS, TH, PROF=1)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1; B=$2; TH=${TH:-1}
KS=${KS:-"6 12 20"}
T=/tmp/idx2uni/ab$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m n s}; do
  eval X=\$F_$F
  set -- $X; FILE=$1; NX=$2; NY=$3; NZ=$4; TY=$5
  for K in $KS; do
    EB=$(python3 -I -c "print(repr(2.0**-$K))")
    RA=$(taskset -c 8-$((8 + TH - 1)) $A c "$FILE" $NX $NY $NZ $TY $EB $T/a.bin $TH 1 2>/dev/null)
    RB=$(IDX2V6_PROF=${PROF:-0} taskset -c 8-$((8 + TH - 1)) $B c "$FILE" $NX $NY $NZ $TY $EB $T/b.bin $TH 1 2>$T/prof.txt)
    $A d $T/b.bin $T/ab.raw $TH > /dev/null 2>&1; $B d $T/b.bin $T/bb.raw $TH > /dev/null 2>&1
    SS=$(cmp -s $T/a.bin $T/b.bin && echo SAME || echo DIFF); SD=$(cmp -s $T/ab.raw $T/bb.raw && echo SAME || echo DIFF)
    python3 -I - "$RA" "$RB" $F $K "$SS" "$SD" <<'PY'
import json, sys
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
print('%s k%s stream %s dec %s | bytes %d %d psnr %.4f %.4f | enc %.3f -> %.3f (%.2fx) dec %.3f -> %.3f (%.2fx)' % (
    sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], a['bytes'], b['bytes'], a['psnr'], b['psnr'],
    a['enc_s'], b['enc_s'], a['enc_s'] / b['enc_s'], a['dec_s'], b['dec_s'], a['dec_s'] / b['dec_s']))
PY
    [ "${PROF:-0}" = 1 ] && sed 's/^/    /' $T/prof.txt
  done
done
rm -rf $T
