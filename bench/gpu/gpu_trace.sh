#!/bin/bash
# GPU timeline of the last Compress (from the last KMinMax to the next inverse kernel): op, start offset, duration, gap
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${B:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
F=${1:-nyx}; E=${2:-1e-4}
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/t.nsys-rep $T/t.sqlite
nsys profile -o $T/t -t cuda --force-overwrite true $B $A 3 -1 $E > $T/tout.txt 2>&1
grep idx2-gpu $T/tout.txt | cut -c1-200
nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/t.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=[(int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r]
ops.sort()
st=[i for i,o in enumerate(ops) if 'KMinMax' in o[2]][-1]
t0=ops[st][0]; prev=t0; agg={}
for s,d,n in ops[st:]:
    if 'KLift3J' in n or 'KRecon' in n or 'KTopTableDec' in n or 'KSepAllInv' in n: break
    nm=n.split('(')[0].replace('void ','').replace('idx2gpu::','')[:60]
    print('%8.1f us  dur %8.1f  gap %7.1f  %s'%((s-t0)/1e3,d/1e3,(s-prev)/1e3,nm))
    prev=s+d
print('end', (prev-t0)/1e3, 'us')
"
