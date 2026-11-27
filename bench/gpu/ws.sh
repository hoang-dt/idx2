#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
for WS in 14500 7250 3600; do
  export IDX2GPU_RANS_WARPSYMS=$WS
  for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do
    set -- $F
    $B "$D/$1" $2 $3 $4 $5 3 -1 1e-2 1e-3 1e-4 | python3 -c '
import sys,json,re
for l in sys.stdin:
    j=json.loads(l); m=re.search(r"\((\d+) chains\)",j["stats"])
    print("WS %5s %-10s %.0e bytes %10d enc %6.1f dec %6.1f warps %s"%(sys.argv[1],sys.argv[2][:9],j["rel_eb"],j["bytes"],j["enc_gbs"],j["dec_gbs"],m.group(1)))' $WS $1
  done
done
