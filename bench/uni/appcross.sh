#!/bin/bash
# idx2App cross test, progressive off (stream v6): CPU- and GPU-encoded streams each decoded on the CPU and on the GPU
# (PSNR vs the input, the decodes vs each other in dB, sizes): appcross.sh <idx2App with --gpu> (env KS, FIELDS)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1; CT=$S/bin/idx2V6Tool-p10
KS=${KS:-"6 12 20"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/axc$$; rm -rf $T; mkdir -p $T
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
    TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))")
    rm -rf $T/c $T/g
    $A --encode "$FILE" --tolerance $TOL --out_dir $T/c --progressive 0 --threads 16 > /dev/null 2>&1
    $A --encode "$FILE" --tolerance $TOL --out_dir $T/g --progressive 0 --gpu > /dev/null 2>&1
    R="$F k$K"
    for E in c g; do
      Sf=$T/$E/$N/$FL.idx2
      [ -f $Sf ] || { R="$R | $E ENCODE FAILED"; continue; }
      rm -f $T/dc.raw $T/dg.raw
      $A --decode $Sf --out_dir $T --out_file dc.raw --threads 16 > /dev/null 2>&1
      $A --decode $Sf --out_dir $T --out_file dg.raw --gpu > /dev/null 2>&1
      R="$R | enc $E $(stat -c %s $Sf) B: cpu-dec $(psnr "$FILE" $T/dc.raw $TY) gpu-dec $(psnr "$FILE" $T/dg.raw $TY) (cpu vs gpu $(psnr $T/dc.raw $T/dg.raw $TY) dB)"
    done
    echo "$R"
  done
done
rm -rf $T
