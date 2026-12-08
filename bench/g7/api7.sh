#!/bin/bash
# g7/api7.sh <field> <tol> [V7] [binary]: CUDA API calls of the last Compress (from its last KMinMax launch to the bench's
# device-to-device copy): per call name the count and total host time, and the span
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH IDX2GPU_V7=${3:-1}
B=${4:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
rm -f $T/a.nsys-rep $T/a.sqlite
nsys profile -o $T/a -t cuda --force-overwrite true $B $A 1 -1 $2 > /dev/null 2>&1
nsys stats --force-export=true -r cuda_api_trace -f csv $T/a.nsys-rep 2>/dev/null | python3 -c "
import csv,sys,collections
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted((int(x['Start (ns)']),int(x['Duration (ns)']),x['Name']) for x in r)
# the last Compress: from the 2nd-to-last ... find launches; use the last cudaMemcpy (DtoH, small) before the bench's D2D copy
idx=[i for i,o in enumerate(ops) if o[2].startswith('cudaMemcpy') and 'Async' not in o[2]]
# the bench: Compress (rep 1) then cudaMalloc + cudaMemcpy D2D: take the last cudaMalloc as the end
mal=[i for i,o in enumerate(ops) if o[2].startswith('cudaMalloc') and not o[2].startswith('cudaMallocHost')]
end=mal[-1] if mal else len(ops)
# start: the cudaLaunchKernel right after the previous rep's cudaDeviceSynchronize
ds=[i for i,o in enumerate(ops) if o[2].startswith('cudaDeviceSynchronize') and i<end]
st=ds[-1]+1
seg=ops[st:end]
t=collections.OrderedDict()
for s,d,n in seg:
    a=t.setdefault(n,[0,0]); a[0]+=1; a[1]+=d
print('span %.1f us (%d calls)'%((seg[-1][0]+seg[-1][1]-seg[0][0])/1e3,len(seg)))
for n,(c,d) in sorted(t.items(),key=lambda x:-x[1][1])[:14]: print('  %-34s %4d %9.1f us'%(n[:34],c,d/1e3))
"
