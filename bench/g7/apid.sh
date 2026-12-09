#!/bin/bash
# g7/apid.sh <field> <tol> [6|7]: CUDA API calls of the last Decompress of a bench run (reps 1): from the bench's
# cudaDeviceSynchronize (T0) to its cudaStreamSynchronize; each call's start (us from T0) and duration
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
if [ "${3:-7}" = 6 ]; then B=$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench; V=0; else B=$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench; V=1; fi
rm -f $T/ad.nsys-rep $T/ad.sqlite
IDX2GPU_V7=$V nsys profile -o $T/ad -t cuda --force-overwrite true $B $A 1 -1 $2 > /dev/null 2>&1
nsys stats --force-export=true -r cuda_api_trace -f csv $T/ad.nsys-rep 2>/dev/null | python3 -c "
import csv, sys
r = list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops = sorted((int(x['Start (ns)']), int(x['Duration (ns)']), x['Name']) for x in r)
# the decode loop: cudaMemset(DOut) + cudaDeviceSynchronize + Decompress + cudaStreamSynchronize; the last one
ss = [i for i, o in enumerate(ops) if o[2].startswith('cudaStreamSynchronize')]
ds = [i for i, o in enumerate(ops) if o[2].startswith('cudaDeviceSynchronize')]
e = ss[-1]
s = max(i for i in ds if i < e)
t0 = ops[s][0] + ops[s][1]
for st, d, n in ops[s + 1:e + 1]:
    print('%8.1f %7.1f  %s' % ((st - t0) / 1e3, d / 1e3, n[:40]))
"
