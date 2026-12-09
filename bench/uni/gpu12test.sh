#!/bin/bash
# GPU progressive (v1.2) encoding: GPU-encoded files decoded by the CPU (full and coarser precision) vs CPU-encoded
# files with the same brick sizes: gpu12test.sh <idx2App with --gpu> (env KS "6 12 20", FIELDS "h m n s")
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; A=$1
KS=${KS:-"6 12 20"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
T=/tmp/idx2uni/g12t$$; rm -rf $T; mkdir -p $T
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw f32"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw f64"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw f32"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw f32"
for F in ${FIELDS:-h m n s}; do
  eval X=\$F_$F
  set -- $X; FILE=$1; TY=$2
  N=$(basename "$FILE" | cut -d- -f1); FL=$(basename "$FILE" | cut -d- -f2)
  RG=$(python3 -I -c "import numpy as np; a=np.fromfile('$FILE', dtype=np.float64 if '$TY'=='f64' else np.float32); print(repr(float(a.max())-float(a.min())))")
  for K in $KS; do
    TOL=$(python3 -I -c "print(repr($RG*2.0**-$K))"); TOL4=$(python3 -I -c "print(repr($RG*2.0**-$K*16))")
    rm -rf $T/g $T/c
    timeout 600 $A --encode "$FILE" --tolerance $TOL --out_dir $T/g --gpu > $T/ge.txt 2>&1 || { echo "$F k$K GPU ENCODE FAILED: $(tail -2 $T/ge.txt)"; continue; }
    BS=$(grep -o "brick-size [0-9 ]*" $T/g/$N/$FL.idx2 | cut -d' ' -f2-)
    timeout 600 $A --encode "$FILE" --tolerance $TOL --out_dir $T/c --brick_size $BS > /dev/null 2>&1
    $A --decode $T/g/$N/$FL.idx2 --in_dir $T/g --out_dir $T --out_file dg.raw > /dev/null 2>&1
    $A --decode $T/c/$N/$FL.idx2 --in_dir $T/c --out_dir $T --out_file dc.raw > /dev/null 2>&1
    $A --decode $T/g/$N/$FL.idx2 --in_dir $T/g --out_dir $T --out_file dg4.raw --tolerance $TOL4 > /dev/null 2>&1
    $A --decode $T/c/$N/$FL.idx2 --in_dir $T/c --out_dir $T --out_file dc4.raw --tolerance $TOL4 > /dev/null 2>&1
    PG=$(python3 $S/one/psnr.py "$FILE" $T/dg.raw $TY | awk '{print $2}'); PC=$(python3 $S/one/psnr.py "$FILE" $T/dc.raw $TY | awk '{print $2}')
    PG4=$(python3 $S/one/psnr.py "$FILE" $T/dg4.raw $TY | awk '{print $2}'); PC4=$(python3 $S/one/psnr.py "$FILE" $T/dc4.raw $TY | awk '{print $2}')
    BG=$(du -sb $T/g/$N | cut -f1); BC=$(du -sb $T/c/$N | cut -f1)
    python3 -I -c "print('$F k$K bricks $BS | GPU-encoded %d bytes (%+.3f%% vs CPU %d) | psnr full %s (CPU %s) coarse x16 %s (CPU %s)' % ($BG, 100.0 * ($BG / $BC - 1), $BC, '$PG', '$PC', '$PG4', '$PC4'))"
  done
done
rm -rf $T
