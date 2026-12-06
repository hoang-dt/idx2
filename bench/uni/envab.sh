#!/bin/bash
# one build under two env settings, interleaved rounds: bytes, enc / dec GB/s (best), B/A:
# envab.sh <bin> <VAR=a> <VAR=b> [fields] [KS "16 18 20"] [rounds 2] [reps 5]
D=/tmp/idx2bench/data; B=$1; EA=$2; EB=$3
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
KS=${5:-"16 18 20"}; R=${6:-2}; N=${7:-5}
TOLS=$(python3 -I -c "print(' '.join(repr(2.0**-k) for k in [$(echo $KS | tr ' ' ',')]))")
T=/tmp/idx2uni/eab$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"
for F in ${4:-h m n s}; do
  eval X=\$F_$F
  for r in $(seq $R); do
    env $EA $B $X $N -1 $TOLS >> $T/a.json 2>/dev/null
    env $EB $B $X $N -1 $TOLS >> $T/b.json 2>/dev/null
  done
  python3 -I - $T $F <<'PY'
import json, sys
T, F = sys.argv[1], sys.argv[2]
def load(f):
    d = {}
    for l in open(f):
        if not l.startswith('{'): continue
        j = json.loads(l); k = j['rel_eb']
        if 'error' in j: print('error', j); continue
        if k not in d: d[k] = j
        else:
            d[k]['enc_gbs'] = max(d[k]['enc_gbs'], j['enc_gbs']); d[k]['dec_gbs'] = max(d[k]['dec_gbs'], j['dec_gbs'])
    return d
a, b = load(T + '/a.json'), load(T + '/b.json')
for k in sorted(a, reverse=True):
    x, y = a[k], b[k]
    print('%s eb %.3g | bytes %d %d (%+.3f%%) | psnr %.3f %.3f | enc %.1f %.1f (%.3f) dec %.1f %.1f (%.3f)' % (
        F, k, x['bytes'], y['bytes'], 100 * (y['bytes'] / x['bytes'] - 1), x['psnr'], y['psnr'],
        x['enc_gbs'], y['enc_gbs'], y['enc_gbs'] / x['enc_gbs'], x['dec_gbs'], y['dec_gbs'], y['dec_gbs'] / x['dec_gbs']))
PY
  rm -f $T/*.json
done
rm -rf $T
