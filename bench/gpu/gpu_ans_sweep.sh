#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
for cfg in "65536 0 0" "65536 1 0" "65536 1 4" "262144 1 4" "1048576 1 4" "1048576 1 8" "4194304 1 4" "1048576 2 4"; do
  set -- $cfg
  echo "== cs $1 states $2 sub $3"
  IDX2GPU_ANS_CS=$1 IDX2GPU_ANS_STATES=$2 IDX2GPU_ANS_SUB=$3 $B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 3 -1 0.001 0.00001 | grep -o '"bpv":[0-9.]*\|"enc_gbs":[0-9.]*,"dec_gbs":[0-9.]*\|payload [0-9]* bytes (stored [0-9]*' | paste -sd' '
  IDX2GPU_ANS_CS=$1 IDX2GPU_ANS_STATES=$2 IDX2GPU_ANS_SUB=$3 $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 3 -1 0.01 0.0001 | grep -o '"bpv":[0-9.]*\|"enc_gbs":[0-9.]*,"dec_gbs":[0-9.]*\|payload [0-9]* bytes (stored [0-9]*' | paste -sd' '
done
