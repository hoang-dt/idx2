#!/bin/bash
# Progressive on (v1.2 files): CPU (16 threads) vs GPU encode and decode, whole-process wall times (file I/O and, for the
# GPU, CUDA start-up included) and the GPU's own times: prog12speed.sh <idx2App with --gpu> (env KS, FIELDS)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1
KS=${KS:-"6 12 20"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/p12s$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw f32"
ms() { python3 -c "print('%.0f' % (1000 * ($2 - $1)))"; }
for F in ${FIELDS:-h m n s}; do
  eval X=\$F_$F
  set -- $X; FILE=$1; TY=$2
  N=$(basename "$FILE" | cut -d- -f1); FL=$(basename "$FILE" | cut -d- -f2)
  RG=$(python3 -I -c "import numpy as np; a=np.fromfile('$FILE', dtype=np.float64 if '$TY'=='f64' else np.float32); print(repr(float(a.max())-float(a.min())))")
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))")
    rm -rf $T/c $T/g
    T0=$(date +%s.%N); $A --encode "$FILE" --tolerance $TOL --out_dir $T/c --threads 16 > /dev/null 2>&1; T1=$(date +%s.%N)
    $A --encode "$FILE" --tolerance $TOL --out_dir $T/g --gpu > $T/ge.txt 2>&1; T2=$(date +%s.%N)
    GE=$(grep -o "gpu v1.2 encode: [0-9.]*" $T/ge.txt | awk '{print $4}')
    rm -f $T/*.raw; T3=$(date +%s.%N); $A --decode $T/c/$N/$FL.idx2 --in_dir $T/c --out_dir $T --out_file dc.raw --threads 16 > /dev/null 2>&1; T4=$(date +%s.%N)
    rm -f $T/*.raw; T5=$(date +%s.%N); IDX2GPU_V12REPS=2 $A --decode $T/c/$N/$FL.idx2 --in_dir $T/c --out_dir $T --out_file dg.raw --gpu > $T/gd.txt 2>&1; T6=$(date +%s.%N)
    GD=$(grep -o "host (chunks) [0-9.]* ms, gpu [0-9.]*" $T/gd.txt | awk '{print $3 "+" $6}')
    echo "$F k$K | bytes cpu $(du -sb $T/c/$N | cut -f1) gpu $(du -sb $T/g/$N | cut -f1) | encode wall cpu16 $(ms $T0 $T1) ms gpu $(ms $T1 $T2) ms (gpu part $GE ms) | decode wall cpu16 $(ms $T3 $T4) ms gpu $(ms $T5 $T6) ms (warm: host+gpu $GD ms)"
  done
done
rm -rf $T
