#!/bin/bash
# df64 vs double (encoder IDX2GPU_DF64, decoder IDX2GPU_DF64D) on the double-transform cases
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
[ "$1" = build ] && { export PATH=/usr/local/cuda-13.1.0/bin:$PATH; cmake --build $S/src/build-gpu -j 32 --target idx2GpuBench > $S/v5build.log 2>&1; echo "build exit $?"; grep " error" $S/v5build.log | head; }
for F in "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; do
for C in "0 0" "1 0" "0 1" "1 1"; do
  set -- $C
  IDX2GPU_DF64=$1 IDX2GPU_DF64D=$2 $B $D/$F 3 -1 ${EB:-1e-6} | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        j=json.loads(l); print("%-10s eb %s enc-df %s dec-df %s bytes %10d psnr %.4f enc %6.1f dec %6.1f"%(sys.argv[1][:10],j["rel_eb"],sys.argv[2],sys.argv[3],j["bytes"],j["psnr"],j["enc_gbs"],j["dec_gbs"]))' "$F" $1 $2
done; done
