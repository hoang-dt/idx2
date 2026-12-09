#!/bin/bash
# gk.sh <field> <tol> [binary]: all GPU kernels of one idx2GpuBench run (1 rep + warm-up), total us and count per kernel
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=${3:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench}
F=$1; E=$2
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/k.nsys-rep $T/k.sqlite
nsys profile -o $T/k -t cuda --force-overwrite true $B $A 1 -1 $E > $T/kout.txt 2>&1
grep -o '"enc_gbs":[0-9.]*\|"dec_gbs":[0-9.]*' $T/kout.txt | paste -sd' '
nsys stats --force-export=true -r cuda_gpu_trace -f csv $T/k.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,re
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
# the last rep: from the last KMinMax (encoder start) to the end; split at the first kernel not in the encoder set
st=[i for i,o in enumerate(ops) if 'KMinMax' in o[2]][-1]
seq=[]
for s,d,n in ops[st:]:
    nm=re.sub(r'<.*','',n.split('(')[0].replace('void ','').replace('idx2gpu::',''))[:40]
    if 'cub::' in n: nm='cub'
    seq.append((s,d,nm))
for s,d,nm in seq: print('%9.1f %8.1f %s'%((s-seq[0][0])/1e3,d/1e3,nm))
" > $T/kseq.txt
wc -l < $T/kseq.txt
