#!/bin/bash
# g7/span.sh <field> <tol> [reps]: GPU spans (first kernel start -> last kernel end) of each encode and decode of one bench
# run with [reps] repetitions, v6 (master build) and v7 (srcg7 build); medians. Env B6 / B7: other binaries.
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/span; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
F=$1; E=$2; R=${3:-7}
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
for V in 6 7; do
  if [ $V = 6 ]; then BIN=${B6:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench}; EV=0; else BIN=${B7:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}; EV=1; fi
  rm -f $T/s$V.nsys-rep $T/s$V.sqlite
  env IDX2GPU_V7=$EV nsys profile -o $T/s$V -t cuda --force-overwrite true $BIN $A $R -1 $E > /dev/null 2>&1
  nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/s$V.nsys-rep 2>/dev/null | python3 -c "
import csv, sys, statistics as st
r = list(csv.DictReader(l for l in sys.stdin if ',' in l))
k = sorted((int(x['Start (ns)']), int(x['Duration (ns)']), x['Name']) for x in r if '[CUDA' not in x['Name'])
# an encode starts at KMinMax and ends at the last kernel before the next KMinMax / KTopTableDec
enc, dec = [], []
cur = None
for s, d, n in k:
    if 'KMinMax' in n or 'KTopTableDec' in n:
        if cur: (enc if cur[0] == 'e' else dec).append(cur[2] - cur[1])
        cur = ['e' if 'KMinMax' in n else 'd', s, s + d]
    elif cur:
        cur[2] = max(cur[2], s + d)
if cur: (enc if cur[0] == 'e' else dec).append(cur[2] - cur[1])
print('v$V $F $E: %d encodes, span median %.1f us (min %.1f); %d decodes, span median %.1f us (min %.1f)' % (len(enc), st.median(enc) / 1e3, min(enc) / 1e3, len(dec), st.median(dec) / 1e3, min(dec) / 1e3))
"
done
