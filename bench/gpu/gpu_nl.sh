#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for c in "32 4096" "16 4096" "8 4096" "4 4096" "8 8192" "8 2048"; do set -- $c
 echo "NLy $1 NLx $2: $(IDX2GPU_NLY=$1 IDX2GPU_NLX=$2 $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 3 -1 1e-4 | grep -o '"psnr":[0-9.]*\|"enc_s":[0-9.]*,"dec_s":[0-9.]*' | paste -sd' ')"
done
