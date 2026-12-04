#!/bin/bash
# Decoder GPU time per kernel (summed over launches) of the last Decompress, baseline vs current binary, several cases.
# usage: dtrace2.sh nyx:1e-2,hurricane:1e-2 [binA] [binB]
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
BA=${2:-$S/bin/idx2GpuBench.base}; BB=${3:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
for C in $(echo ${1:-nyx:1e-2} | tr , " "); do
  F=${C%%:*}; E=${C##*:}
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for V in A B; do
    if [ $V = A ]; then X=$BA; else X=$BB; fi
    rm -f $T/d.nsys-rep $T/d.sqlite
    nsys profile -o $T/d -t cuda --force-overwrite true $X $A 3 -1 $E > $T/dout.txt 2>&1
    echo "== $F $E $V: $(grep -o '"dec_s":[0-9.]*\|"dec_gbs":[0-9.]*' $T/dout.txt | paste -sd' ')"
    nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/d.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
st=[i for i,o in enumerate(ops) if 'KTopTableDec' in o[2]][-1]
t0=ops[st][0]; agg={}; end=t0
for s,d,n in ops[st:]:
    if 'KMinMax' in n or ('memcpy' in n and d > 100000): break
    nm=re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:40]
    if 'cub::' in n: nm='cub scans'
    a=agg.setdefault(nm,[0,0]); a[0]+=d; a[1]+=1
    end=max(end,s+d)
for nm in sorted(agg,key=lambda k:-agg[k][0]):
    if agg[nm][0]>=5000: print('   %-40s %8.1f us  x%d'%(nm,agg[nm][0]/1e3,agg[nm][1]))
print('   span %.1f us'%((end-t0)/1e3))
"
  done
done
