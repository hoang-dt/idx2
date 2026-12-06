#!/bin/bash
# Per-warp encoder / decoder cycles (IDX2GPU_WARPSTAT) of one case: wstat6.sh <binary> <field> <tol> [out csv]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
case $2 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
O=${4:-/tmp/idx2uni_wstat.csv}
IDX2GPU_WARPSTAT=$O $1 $A 1 -1 $3 > /dev/null
python3 -I - $O <<'PY'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
for x in r:
    f = int(x['frames']); x['wsteps'] = str(f & 0xFFFFFFFF); x['rounds'] = str(f >> 32)
for k in ['enc_clk', 'dec_clk', 'symbols', 'units', 'wsteps', 'rounds']:
    v = sorted(int(x[k]) for x in r)
    n = len(v); m = sum(v) / n
    if k == 'wsteps': print('   enc cycles per warp-step %.0f, symbols per warp-step %.2f' % (sum(int(x['enc_clk']) for x in r) / max(1, sum(int(x['wsteps']) for x in r)), sum(int(x['symbols']) for x in r) / max(1, sum(int(x['wsteps']) for x in r))))
    print('%-8s warps %d mean %.0f p50 %d p90 %d p99 %d max %d max/mean %.2f' % (k, n, m, v[n // 2], v[int(n * .9)], v[int(n * .99)], v[-1], v[-1] / max(m, 1)))
PY
