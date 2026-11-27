#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; do
for M in ${MBS:-0 20 40}; do for P in 0 1; do
  IDX2GPU_BANDL2=$P IDX2GPU_BANDMB=$M $B $D/$F 5 -1 1e-2 1e-4 | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s eb %s band %3s MB l2 %s dec %6.1f psnr %.4f"%(sys.argv[1][:10],j["rel_eb"],sys.argv[2],sys.argv[3],j["dec_gbs"],j["psnr"]))' "$F" $M $P
done; done; done
