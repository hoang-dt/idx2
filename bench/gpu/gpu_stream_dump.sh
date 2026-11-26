#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=/tmp/idx2bench/streams; rm -rf $O; mkdir -p $O
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
EB="1e-2 1e-3 1e-4 1e-5"
IDX2GPU_DUMP_STREAM=$O/hurricane $B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 1 -1 $EB > /dev/null
IDX2GPU_DUMP_STREAM=$O/nyx $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 $EB > /dev/null
IDX2GPU_DUMP_STREAM=$O/scale $B "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 1 -1 $EB > /dev/null
IDX2GPU_DUMP_STREAM=$O/miranda $B "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 1 -1 $EB > /dev/null
python3 -c "import zstandard" 2>/dev/null || pip install --user -q zstandard 2>&1 | tail -1
python3 $S/stream_study.py $O/
