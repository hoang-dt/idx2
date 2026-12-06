#!/bin/bash
# decode-stage profiles: in-memory (idx2Bench) vs files (idx2App), Hurricane k12: mbprof.sh <idx2Bench> <idx2App>
D=/tmp/idx2bench/data; FILE="$D/hurricane-TC-[500-500-100]-Float32.raw"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive IDX2_PROF=1 IDX2GPU_V12PROF=1
echo "== bench (memory)"
taskset -c 32-47 $1 "$FILE" --ks 12 --threads 16 --reps 1 --modes cpu12,gpu12 2>&1 | grep "dprof\|v12job\|v12dec\|^@@" | cut -c1-400
T=/tmp/idx2uni/mbp$$; rm -rf $T; mkdir -p $T
TOL=$(python3 -I -c "print(repr(106.201145*2.0**-12))")
taskset -c 32-47 $2 --encode "$FILE" --tolerance $TOL --out_dir $T --threads 16 > /dev/null 2>&1
echo "== app (files), cpu 16 threads"
for r in 1 2; do /usr/bin/time -f "wall %e s" taskset -c 32-47 $2 --decode $T/hurricane/TC.idx2 --in_dir $T --out_dir $T --out_file d.raw --threads 16 2>&1 | grep "dprof\|wall\|total decode"; done
echo "== app (files), gpu"
IDX2GPU_V12REPS=2 taskset -c 32-47 $2 --decode $T/hurricane/TC.idx2 --in_dir $T --out_dir $T --out_file d.raw --gpu 2>&1 | grep "v12job\|v12dec\|gpu v1.2"
rm -rf $T
