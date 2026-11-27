#!/bin/bash
# rANS warp count (IDX2GPU_RANS_WARPFILL, IDX2GPU_RANS_WARPSYMS): bytes, enc, dec
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; do
for W in ${WS:-"1200 3600" "2272 1800" "4544 900"}; do
  set -- $W
  IDX2GPU_RANS_WARPFILL=$1 IDX2GPU_RANS_WARPSYMS=$2 $B $D/$F 5 -1 ${EB:-1e-2 1e-4 1e-5} | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s eb %s W %5s bytes %10d enc %6.1f dec %6.1f"%(sys.argv[1][:10],j["rel_eb"],sys.argv[2],j["bytes"],j["enc_gbs"],j["dec_gbs"]))' "$F" $1
done; done
