#!/bin/bash
# Symbol set D vs the masks on the CPU (idx2V6Tool c, IDX2V6_DSET): dtest.sh <tool> [ks] [fields] [threads]
# bytes, PSNR, max error, times of both; the decodes of both streams must be identical (cmp).
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; X=$1; KS=${2:-"4 8 12 16 20"}
FL=${3:-"hurricane miranda nyx scale"}; TH=${4:-16}
T=/tmp/idx2uni/dtest$$; mkdir -p $T
for F in $FL; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"; TY=f32;;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; TY=f32;;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"; TY=f32;;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; TY=f64;;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    R0=$(IDX2V6_DSET=0 $X c $A $E $T/a.bin $TH 1)
    R1=$(IDX2V6_DSET=1 $X c $A $E $T/b.bin $TH 1)
    $X d $T/a.bin $T/a.raw $TH > /dev/null 2>&1; $X d $T/b.bin $T/b.raw $TH > /dev/null 2>&1
    if cmp -s $T/a.raw $T/b.raw; then SAME=same; else SAME=DIFF; fi
    python3 -I -c "
import json
a=json.loads('''$R0'''); b=json.loads('''$R1''')
print('%-9s k%-2s bytes %10d -> %10d (%+.3f%%) psnr %.3f %.3f enc %.3f %.3f dec %.3f %.3f decodes $SAME' % ('$F', '$K',
  a['bytes'], b['bytes'], 100.0*(b['bytes']/a['bytes']-1), a['psnr'], b['psnr'], a['enc_s'], b['enc_s'], a['dec_s'], b['dec_s']))"
  done
done
rm -rf $T
