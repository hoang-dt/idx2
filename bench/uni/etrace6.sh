#!/bin/bash
# (bench/uni copy: default binary srcuni; env IDX2GPU_V6=0 for v5)
# Encoder GPU time per kernel (summed over launches) for one Compress, several field/tolerance cases.
# usage: etrace.sh nyx:1e-2,nyx:1e-4,scale:1e-4 [binary]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${2:-$S/srcuni/build-gpu/Source/Cuda/idx2GpuBench}
for C in $(echo ${1:-nyx:1e-2} | tr , " "); do
  F=${C%%:*}; E=${C##*:}
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  rm -f $T/e.nsys-rep $T/e.sqlite
  nsys profile -o $T/e -t cuda --force-overwrite true $B $A 2 -1 $E > $T/eout.txt 2>&1
  echo "== $F $E: $(grep -o '"bytes":[0-9]*\|"enc_s":[0-9.]*\|"enc_gbs":[0-9.]*' $T/eout.txt | paste -sd' ')"
  nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/e.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
st=[i for i,o in enumerate(ops) if 'KMinMax' in o[2]][-1]
t0=ops[st][0]; agg={}; end=t0; order=[]
for s,d,n in ops[st:]:
    if 'KLift3J' in n or 'KRecon' in n or 'KTopTableDec' in n or 'KSepAllInv' in n: break
    if 'memset' in n and d > 100000: break
    nm=re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:40]
    if 'cub::' in n: nm='cub scans'
    if nm not in agg: agg[nm]=[0,0]; order.append(nm)
    agg[nm][0]+=d; agg[nm][1]+=1
    end=max(end,s+d)
tot=(end-t0)/1e3
busy=sum(v[0] for v in agg.values())/1e3
for nm in sorted(order,key=lambda k:-agg[k][0]):
    if agg[nm][0]>=5000: print('   %-40s %8.1f us  x%-3d  %5.1f%%'%(nm,agg[nm][0]/1e3,agg[nm][1],100*agg[nm][0]/1e3/tot))
print('   span %.1f us, kernel-busy sum %.1f us'%(tot,busy))
"
done
