#!/bin/bash
# host CUDA API calls of the last Compress: apitrace.sh <field> <tol>
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${BIN:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/a.nsys-rep $T/a.sqlite
nsys profile -o $T/a -t cuda --force-overwrite true $B $A 2 -1 $2 > /dev/null 2>&1
nsys stats --force-export=true -r cuda_api_trace -f csv $T/a.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
st=[i for i,o in enumerate(ops) if 'cudaLaunchKernel' in o[2]]
# the last Compress: from the last KMinMax launch is not visible here; use the second-to-last cudaStreamSynchronize block heuristically: print the last 160 calls before the decoder's first sync
n=len(ops)
t0=None
out=[]
for s,d,nm in ops[-int(sys.argv[1]):]:
    if t0 is None: t0=s
    out.append('%9.1f us  dur %7.1f  %s'%((s-t0)/1e3,d/1e3,nm))
print('\n'.join(out))
" ${3:-260}
