#!/bin/bash
# GPU v6 (this build) vs v5 (master's binary), interleaved per rep: v6master.sh <idx2GpuBench v6> <idx2GpuBench master> [reps]
# (env KS, FIELDS, ROUNDS (2): rounds of both runs, best of each)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; B6=$1; B5=$2; R=${3:-5}
KS=${KS:-"6 12 16 20"}
EB=$(python3 -I -c "print(' '.join(repr(2.0**-k) for k in [$(echo $KS | tr ' ' ',')]))")
T=/tmp/idx2uni/vm$$; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${FIELDS:-h m n s}; do
  eval A=\$F_$F
  for r in $(seq ${ROUNDS:-2}); do
    $B5 $A $R -1 $EB >> $T/a.json
    $B6 $A $R -1 $EB >> $T/b.json
  done
  python3 -I - $T $F <<'PY'
import json, sys
T, F = sys.argv[1], sys.argv[2]
def load(f):
    d = {}
    for l in open(f):
        j = json.loads(l)
        k = j['rel_eb']
        if k not in d: d[k] = j
        else:
            d[k]['enc_gbs'] = max(d[k]['enc_gbs'], j['enc_gbs']); d[k]['dec_gbs'] = max(d[k]['dec_gbs'], j['dec_gbs'])
    return d
a, b = load(T + '/a.json'), load(T + '/b.json')
for k in sorted(a, reverse=True):
    x, y = a[k], b[k]
    print('%s eb %.3g | bytes v5m %d v6 %d (%+.2f%%) | psnr %.3f %.3f | enc %.1f %.1f (%.3f) dec %.1f %.1f (%.3f)' % (
        F, k, x['bytes'], y['bytes'], 100 * (y['bytes'] / x['bytes'] - 1), x['psnr'], y['psnr'],
        x['enc_gbs'], y['enc_gbs'], y['enc_gbs'] / x['enc_gbs'], x['dec_gbs'], y['dec_gbs'], y['dec_gbs'] / x['dec_gbs']))
PY
  rm -f $T/*.json
done
rm -rf $T
