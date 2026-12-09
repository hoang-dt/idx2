#!/bin/bash
# g7/dk.sh <field> <tol> [binary]: the GPU decode of a CPU v7 stream (idx2V7Tool c, then idx2GpuBench d, 1 rep):
# per kernel of the last decode its start, duration, and the totals per kernel name
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
BD=${3:-$S/srcg7/build-gpucheck}
F=$1; E=$2
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
[ -f $T/$F.$E.bin ] || $BD/Source/Applications/idx2V7Tool c $A $E $T/$F.$E.bin 16 1 > /dev/null 2>&1
rm -f $T/k.nsys-rep $T/k.sqlite
nsys profile -o $T/k -t cuda --force-overwrite true $BD/Source/Cuda/idx2GpuBench d $T/$F.$E.bin $T/o.raw 1 > $T/kout.txt 2>&1
grep -o '"dec_gbs":[0-9.]*\|"dec_s":[0-9.]*' $T/kout.txt | paste -sd' '
nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/k.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
st=[i for i,o in enumerate(ops) if 'KTopTableDec' in o[2]][-1]
seq=[]
for s,d,n in ops[st:]:
    nm=re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:40]
    if 'cub::' in n: nm='cub'
    seq.append((s,d,nm))
tot={}
for s,d,nm in seq:
    print('%9.1f %8.1f %s'%((s-seq[0][0])/1e3,d/1e3,nm)); tot[nm]=tot.get(nm,0)+d
print('span %.1f us; by kernel:'%((seq[-1][0]+seq[-1][1]-seq[0][0])/1e3))
for k,v in sorted(tot.items(),key=lambda x:-x[1]): print('  %8.1f %s'%(v/1e3,k))
"
