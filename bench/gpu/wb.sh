#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
for WB in 131072 16384 4096 1024; do
  export IDX2GPU_RANS_WARPBITS=$WB
  for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; do
    set -- $F
    $B "$D/$1" $2 $3 $4 $5 3 -1 1e-2 1e-4 1e-6 | python3 -c '
import sys,json,re
for l in sys.stdin:
    j=json.loads(l); m=re.search(r"\((\d+) chains\)",j["stats"])
    print("WB %6s %-10s %.0e bytes %10d enc %6.1f dec %6.1f warps %s"%(sys.argv[1],sys.argv[2][:9],j["rel_eb"],j["bytes"],j["enc_gbs"],j["dec_gbs"],m.group(1)))' $WB $1
  done
done
