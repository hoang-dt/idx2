#!/bin/bash
# one/smoke.sh [tree]: build a tree (build-gpucheck) and smoke-test it: idx2Bench, all four modes, one field / k;
# idx2App v7 on the CPU and the GPU (encode + cross decodes, PSNR)
S=/home/scratch.duongh_ent/idx2bench; TR=${1:-$S/srcland}; D=/tmp/idx2bench/data; T=/tmp/idx2bench/smoke
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
bash $S/g7/build.sh $TR "idx2App idx2Bench idx2GpuBench idx2V7Tool" || exit 1
B=$TR/build-gpucheck/Source/Applications
IN="$D/hurricane-TC-[500-500-100]-Float32.raw"
$B/idx2Bench "$IN" --ks 12 --threads 16 --reps 1 --modes cpu12,cpu7,gpu12,gpu7 --tag smoke 2>&1 | grep "^@@" | python3 -c "
import json, sys
for l in sys.stdin:
    r = json.loads(l[3:])
    print('%-6s bytes %9d psnr %7.2f enc %7.2f ms dec %7.2f ms %s' % (r['mode'], r['bytes'], r['psnr'], r['enc_ms'], r['dec_ms'], r['error']))"
rm -rf $T; mkdir -p $T
TOL=0.01
$B/idx2App --encode "$IN" --tolerance $TOL --out_dir $T/c --progressive 0 --threads 16 > /dev/null 2>&1
$B/idx2App --encode "$IN" --tolerance $TOL --out_dir $T/g --progressive 0 --gpu > /dev/null 2>&1
for S1 in c g; do
  $B/idx2App --decode $T/$S1/hurricane/TC.idx2 --out_dir $T --out_file ${S1}c.raw --threads 16 > /dev/null 2>&1
  $B/idx2App --decode $T/$S1/hurricane/TC.idx2 --out_dir $T --out_file ${S1}g.raw --gpu > /dev/null 2>&1
  echo "v7 $S1-encoded: $(python3 $S/one/psnr.py "$IN" $T/${S1}c.raw f32 $T/${S1}g.raw)"
done
