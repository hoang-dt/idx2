#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
for W in 4 8 16; do
  export IDX2GPU_BFS_WPB=$W
  for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; do
    set -- $F
    $B "$D/$1" $2 $3 $4 $5 3 -1 1e-2 1e-4 1e-6 | python3 -c '
import sys,json
for l in sys.stdin:
    j=json.loads(l); print("WPB %2s %-10s %.0e bytes %10d psnr %.4f enc %6.1f dec %6.1f"%(sys.argv[1],sys.argv[2][:9],j["rel_eb"],j["bytes"],j["psnr"],j["enc_gbs"],j["dec_gbs"]))' $W $1
  done
done
