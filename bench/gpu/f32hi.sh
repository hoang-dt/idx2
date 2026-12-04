#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for F in "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do
for SH in ${SHS:-0 40}; do
  IDX2GPU_F32_SHIFT=$SH $B $D/$F 3 -1 3e-5 1e-5 3e-6 1e-6 5e-7 | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s shift %2s eb %s bpv %.4f psnr %.3f enc %6.1f dec %6.1f %s"%(sys.argv[1][:10],sys.argv[2],j["rel_eb"],j["bpv"],j["psnr"],j["enc_gbs"],j["dec_gbs"],"f32" if "f32tform 1" in j["stats"] else "hi"))' "$F" $SH
done; done
