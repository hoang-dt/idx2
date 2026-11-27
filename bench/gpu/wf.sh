#!/bin/bash
# warp-count sweep (IDX2GPU_RANS_WARPFILL): bytes, enc, dec
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; do
for E in 1e-3 1e-4 1e-5; do
for W in 1200 2400 4800; do
  IDX2GPU_RANS_WARPFILL=$W $B $D/$F 5 -1 $E | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s eb %s W %s bytes %10d enc %6.1f dec %6.1f"%(sys.argv[1][:10],j["rel_eb"],sys.argv[2],j["bytes"],j["enc_gbs"],j["dec_gbs"]))' "$F" $W
done; done; done
