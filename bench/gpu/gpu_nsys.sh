#!/bin/bash
# nsys profile of the idx2 GPU bench (one field, one tolerance): kernel and API summaries
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
F=${1:-nyx}; E=${2:-1e-4}
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/p.nsys-rep $T/p.sqlite
nsys profile -o $T/p -t cuda,nvtx --force-overwrite true $B $A 3 -1 $E > $T/out.txt 2>&1
grep idx2-gpu $T/out.txt | cut -c1-260
nsys stats --force-export=true -r cuda_gpu_kern_sum -f csv $T/p.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
tot=sum(float(x['Total Time (ns)']) for x in r)
for x in r[:25]: print('%6.1f%% %10.3f ms %6s calls  %s'%(100*float(x['Total Time (ns)'])/tot, float(x['Total Time (ns)'])/1e6, x['Instances'], x['Name'][:110]))
print('total kernel ms', tot/1e6)"
nsys stats --force-export=true -r cuda_api_sum -f csv $T/p.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
for x in r[:12]: print('%10.3f ms %6s calls  %s'%(float(x['Total Time (ns)'])/1e6, x['Num Calls'], x['Name']))"
