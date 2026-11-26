#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for m in 7 3 4 0; do
IDX2GPU_LIFTAXES=$m nsys profile -o $T/a -t cuda --force-overwrite true $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 3 -1 1e-4 > /dev/null 2>&1
echo "mask $m:"; nsys stats --force-export=true -r cuda_gpu_kern_sum -f csv $T/a.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
for x in csv.DictReader(l for l in sys.stdin if ',' in l):
    if 'KLift3' in x['Name']: print('   %-10s %.2f ms/call'%(x['Name'][16:24], float(x['Total Time (ns)'])/float(x['Instances'])/1e6))"
done
