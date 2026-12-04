#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do
for P in 0 3; do
  IDX2GPU_PARLIFT=$P $B $D/$F 5 -1 1e-2 1e-4 1e-6 | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s eb %s par %s bytes %d psnr %.4f enc %6.1f dec %6.1f"%(sys.argv[1][:10],j["rel_eb"],sys.argv[2],j["bytes"],j["psnr"],j["enc_gbs"],j["dec_gbs"]))' "$F" $P
done; done
