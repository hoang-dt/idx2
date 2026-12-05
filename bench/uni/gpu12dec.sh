#!/bin/bash
# GPU progressive (v1.2) decoding: CPU-encoded (and GPU-encoded) files decoded on the GPU vs the CPU decoder, full and
# 16x coarser precision: gpu12dec.sh <idx2App with --gpu> (env KS "6 12 20", FIELDS "h m n s", GENC=1: GPU-encoded too)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1; CT=$S/bin/idx2V6Tool-p10
KS=${KS:-"6 12 20"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/g12d$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw f32"
psnr() { $CT cmp "$1" "$2" $3 | awk '{print $(NF-1)}'; }
for F in ${FIELDS:-h m n s}; do
  eval X=\$F_$F
  set -- $X; FILE=$1; TY=$2
  N=$(basename "$FILE" | cut -d- -f1); FL=$(basename "$FILE" | cut -d- -f2)
  RG=$(python3 -I -c "import numpy as np; a=np.fromfile('$FILE', dtype=np.float64 if '$TY'=='f64' else np.float32); print(repr(float(a.max())-float(a.min())))")
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))"); TOL4=$(python3 -I -c "print(repr($RG*2.0**-$K*16))")
    ENCS="c"; [ "${GENC:-0}" = 1 ] && ENCS="c g"
    for E in $ENCS; do
      rm -rf $T/e
      if [ $E = g ]; then timeout 600 $A --encode "$FILE" --tolerance $TOL --out_dir $T/e --gpu > $T/enc.txt 2>&1
      else timeout 600 $A --encode "$FILE" --tolerance $TOL --out_dir $T/e > $T/enc.txt 2>&1; fi
      [ -f $T/e/$N/$FL.idx2 ] || { echo "$F k$K $E ENCODE FAILED: $(tail -2 $T/enc.txt)"; continue; }
      for Q in full x16; do
        TQ=""; [ $Q = x16 ] && TQ="--tolerance $TOL4"
        rm -f $T/dc.raw $T/dg.raw
        $A --decode $T/e/$N/$FL.idx2 --in_dir $T/e --out_dir $T --out_file dc.raw $TQ > /dev/null 2>&1
        $A --decode $T/e/$N/$FL.idx2 --in_dir $T/e --out_dir $T --out_file dc16.raw $TQ --threads 16 > /dev/null 2>&1
        TH=$(cmp -s $T/dc.raw $T/dc16.raw && echo "cpu16=cpu1" || echo "CPU16 DIFFERS")
        timeout 600 $A --decode $T/e/$N/$FL.idx2 --in_dir $T/e --out_dir $T --out_file dg.raw $TQ --gpu > $T/gd.txt 2>&1 || { echo "$F k$K enc $E $Q GPU DECODE FAILED: $(tail -2 $T/gd.txt)"; continue; }
        echo "$F k$K enc $E $Q | psnr CPU-dec $(psnr "$FILE" $T/dc.raw $TY) GPU-dec $(psnr "$FILE" $T/dg.raw $TY) | GPU vs CPU decode $(psnr $T/dc.raw $T/dg.raw $TY) dB | $TH | $(grep -o 'gpu v1.2 decode.*' $T/gd.txt)"
      done
    done
  done
done
rm -rf $T
