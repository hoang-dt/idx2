#!/bin/bash
# g7/gk7.sh <field> <tol> [V7 (1)] [binary]: nsys of one bench run (1 rep + warm-up): the last encode (from the last
# KMinMax) and decode (from its KTopTableDec) summed by kernel, with spans
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH IDX2GPU_V7=${3:-1}
B=${4:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/g.nsys-rep $T/g.sqlite
nsys profile -o $T/g -t cuda --force-overwrite true $B $A 1 -1 $2 > $T/gout.txt 2>&1
grep -o '"bytes":[0-9]*\|"enc_gbs":[0-9.]*\|"dec_gbs":[0-9.]*' $T/gout.txt | paste -sd' '
nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/g.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
def nm(n):
    if 'cub::' in n: return 'cub'
    return re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:40]
st=[i for i,o in enumerate(ops) if 'KMinMax' in o[2]][-1]
dd=[i for i,o in enumerate(ops) if 'KTopTableDec' in o[2]]
dd=[i for i in dd if i>st]
de=dd[0] if dd else len(ops)
for title,seg in (('encode',ops[st:de]),('decode',ops[de:])):
    if not seg: continue
    tot={}
    for s,d,n in seg: tot[nm(n)]=tot.get(nm(n),0)+d
    print('%s span %.1f us, busy %.1f us:'%(title,(seg[-1][0]+seg[-1][1]-seg[0][0])/1e3,sum(tot.values())/1e3))
    for k,v in sorted(tot.items(),key=lambda x:-x[1])[:14]: print('  %8.1f %s'%(v/1e3,k))
"
