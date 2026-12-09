#!/bin/bash
# g7/tl7.sh <field> <tol> [enc|dec] [V7]: the timeline (start, duration, gap before, name, bytes for copies/memsets) of
# the last encode or the last decode of one bench run
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH IDX2GPU_V7=${4:-1}
B=${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/t.nsys-rep $T/t.sqlite
nsys profile -o $T/t -t cuda --force-overwrite true $B $A 1 -1 $2 > $T/tout.txt 2>&1
nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/t.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name'],x.get('Bytes (MB)','')) for x in r)
def nm(n):
    if 'cub::' in n: return 'cub'
    return re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:34]
mm=[i for i,o in enumerate(ops) if 'KMinMax' in o[2]]
dd=[i for i,o in enumerate(ops) if 'KTopTableDec' in o[2]]
if '$3'=='dec':
    a=dd[-1]; b=len(ops)
    for i in range(a,len(ops)):
        if 'memcpy Device-to-Host' in ops[i][2] and float(ops[i][3] or 0)>1: b=i; break
else:
    a=mm[-1]; b=[i for i in dd if i>a][0]
prev=ops[a][0]
for s,d,n,by in ops[a:b]:
    print('%9.1f %8.1f %8.1f  %-34s %s'%((s-ops[a][0])/1e3,d/1e3,(s-prev)/1e3,nm(n),by)); prev=s+d
"
