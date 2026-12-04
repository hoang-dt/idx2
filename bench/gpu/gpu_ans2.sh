#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for c in "1048576 4" "1048576 16" "1048576 64" "262144 16" "262144 64" "131072 64"; do set -- $c
 echo "cs $1 sub $2"
 IDX2GPU_ANS_CS=$1 IDX2GPU_ANS_SUB=$2 $B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 3 -1 0.003 0.00001 | grep -o '"bpv":[0-9.]*\|"enc_s":[0-9.]*,"dec_s":[0-9.]*' | paste -sd' '
 IDX2GPU_ANS_CS=$1 IDX2GPU_ANS_SUB=$2 $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 3 -1 0.003 0.00001 | grep -o '"bpv":[0-9.]*\|"enc_s":[0-9.]*,"dec_s":[0-9.]*' | paste -sd' '
done
