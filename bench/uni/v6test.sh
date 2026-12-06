#!/bin/bash
# v6 vs v5 on the GPU: decoded arrays identical, bytes, enc/dec GB/s: v6test.sh <idx2GpuBench> [reps] (env KS, FIELDS;
# V6ENV="VAR=x ...": env of the v6 run only)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; B=$1; R=${2:-3}
KS=${KS:-"6 12 20"}
EB=$(python3 -I -c "print(' '.join(repr(2.0**-k) for k in [$(echo $KS | tr ' ' ',')]))")
T=/tmp/idx2uni/v6t$$; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m n s}; do
  eval A=\$F_$F
  IDX2GPU_V6=0 IDX2GPU_DUMP=$T/a $B $A $R -1 $EB > $T/a.json
  env $V6ENV IDX2GPU_DUMP=$T/b $B $A $R -1 $EB > $T/b.json
  python3 -I - $T $F <<'PY'
import json, sys, filecmp
T, F = sys.argv[1], sys.argv[2]
a = [json.loads(l) for l in open(T + '/a.json')]; b = [json.loads(l) for l in open(T + '/b.json')]
for i, (x, y) in enumerate(zip(a, b)):
    if 'error' in x or 'error' in y:
        print(F, i, 'ERROR', x.get('error'), y.get('error')); continue
    same = filecmp.cmp('%s/a.%d.raw' % (T, i), '%s/b.%d.raw' % (T, i), shallow=False)
    print('%s eb %.3g dec %s | bytes v5 %d v6 %d (%+.2f%%) | psnr %.3f %.3f | enc %.1f %.1f (%.3f) dec %.1f %.1f (%.3f)' % (
        F, x['rel_eb'], 'SAME' if same else 'DIFF', x['bytes'], y['bytes'], 100 * (y['bytes'] / x['bytes'] - 1), x['psnr'], y['psnr'],
        x['enc_gbs'], y['enc_gbs'], y['enc_gbs'] / x['enc_gbs'], x['dec_gbs'], y['dec_gbs'], y['dec_gbs'] / x['dec_gbs']))
PY
  rm -f $T/*.raw
done
rm -rf $T
