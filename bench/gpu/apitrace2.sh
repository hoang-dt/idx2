#!/bin/bash
# host CUDA API calls during the last Compress (between the last two KMinMax-sized windows): uses the GPU trace to find
# the last KMinMax start and prints the API calls from then until the next cudaDeviceSynchronize
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${BIN:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/b.nsys-rep $T/b.sqlite
nsys profile -o $T/b -t cuda --force-overwrite true $B $A 2 -1 $2 > /dev/null 2>&1
nsys export --type sqlite --force-overwrite true -o $T/b.sqlite $T/b.nsys-rep > /dev/null 2>&1
python3 - $T/b.sqlite <<'PY'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
k = c.execute("select start, end, demangledName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
mm = [r for r in k if 'KMinMax' in names.get(r[2], '')]
t0 = mm[-1][0]
# the API rows
api = c.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
kc = {r[3]: names.get(r[2], '') for r in k}
# the API call that launched the last KMinMax
corr = mm[-1][3]
a0 = [r for r in api if r[3] == corr][0][0]
for s, e, n, cid in api:
    if s < a0 - 5000: continue
    nm = names.get(n, '?')
    if 'cudaDeviceSynchronize' in nm and s > a0: print('%9.1f  dur %7.1f  %s' % ((s - a0) / 1e3, (e - s) / 1e3, nm)); break
    kn = kc.get(cid, '')
    print('%9.1f  dur %7.1f  %s %s' % ((s - a0) / 1e3, (e - s) / 1e3, nm.replace('_v3020', '').replace('_v7000', ''), kn[:50]))
PY
