#!/bin/bash
# brickgroup.sh <idx2App> [fields] [rel tols] [groups] [gpu]: v1.2 files encoded with --brick_group G (default 8 2 1;
# 8 is the encoder's default), their total size, and decode times per G:
#   GPU (best of 5): host (chunks) + gpu ms, and the KDecode12 kernel alone (IDX2GPU_V12PROF), for full, downsampled
#   (1 1 1, 2 2 2, the coarsest level) and region decodes;
#   CPU (16 threads, best of 3; not with a 5th argument "gpu"): full and region decodes.
# Every output must be byte-identical to G = 8's (the brick streams are the same; only the chunk headers differ).
X=${1:-/tmp/idx2bench/srcres/build-gpucheck/Source/Applications/idx2App}
D=/tmp/idx2bench/data; T=/tmp/idx2bench/bgroup
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
best() { sort -g | head -1; }
for F in ${2:-nyx hurricane scale miranda}; do
  case $F in
    nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; NM=nyx; FD=temperature; TY=f32; RG="--first 100 37 200 --last 355 300 419";;
    hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; NM=hurricane; FD=TC; TY=f32; RG="--first 33 100 10 --last 400 333 77";;
    scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; NM=scale; FD=T; TY=f32; RG="--first 300 5 20 --last 1100 700 90";;
    miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; NM=miranda; FD=velocityx; TY=f64; RG="--first 50 100 30 --last 149 179 99";;
  esac
  RANGE=$(python3 -c "import numpy as np; a=np.fromfile('$IN',dtype=np.float32 if '$TY'=='f32' else np.float64); print(repr(float(a.max())-float(a.min())))")
  for E in ${3:-1e-4}; do
    TOL=$(python3 -c "print(repr($E*$RANGE))")
    rm -rf $T; mkdir -p $T/o
    for G in ${4:-8 2 1}; do
      $X --encode "$IN" --tolerance $TOL --out_dir $T/g$G --brick_group $G --threads 16 > $T/o/enc$G.log 2>&1 ||
        { echo "$F $E g$G: encode failed"; tail -3 $T/o/enc$G.log; continue; }
      grep -q "(brick-group $G)" $T/g$G/$NM/$FD.idx2 || echo "$F $E g$G: the metadata does not say brick-group $G"
      SZ=$(du -sb $T/g$G | awk '{print $1}')
      printf "%-9s %s g%-2s bytes %10d\n" $F $E $G $SZ
      K=0
      while read -r OPT; do
        K=$((K + 1))
        IDX2GPU_V12PROF=1 IDX2GPU_V12REPS=5 $X --decode $T/g$G/$NM/$FD.idx2 --out_dir $T/o --out_file gpu$G.$K.raw --gpu $OPT \
          > $T/o/g$G.$K.log 2>&1 || { echo "  [$OPT] GPU decode failed: $(tail -1 $T/o/g$G.$K.log)"; continue; }
        HG=$(grep "gpu v1.2 decode" $T/o/g$G.$K.log | sed 's/.*host (chunks) \([0-9.]*\) ms, gpu \([0-9.]*\) ms/\1 \2/')
        KD=$(grep "KDecode12" $T/o/g$G.$K.log | sed 's/.*KDecode12 \([0-9.]*\) ms.*/\1/' | best)
        NT=$(grep "KDecode12" $T/o/g$G.$K.log | head -1 | sed 's/.*(\([0-9]*\) + \([0-9]*\) tasks.*/\1+\2/')
        ID=""
        if [ "$G" != 8 ] && [ -f $T/o/gpu8.$K.raw ]; then cmp -s $T/o/gpu8.$K.raw $T/o/gpu$G.$K.raw && ID=same || ID=DIFF; fi
        printf "  gpu %-44s host %7.2f gpu %7.2f  KDecode12 %7.3f ms  tasks %-11s %s\n" "[$OPT]" $HG "$KD" "$NT" "$ID"
        [ "$G" != 8 ] && rm -f $T/o/gpu$G.$K.raw
      done <<EOF

--downsampling 1 1 1
--downsampling 2 2 2
--downsampling 9 9 9
$RG
$RG --downsampling 1 1 1
EOF
      K=0
      [ "$5" = gpu ] || while read -r OPT; do
        K=$((K + 1))
        CT=$(for R in 1 2 3; do
          $X --decode $T/g$G/$NM/$FD.idx2 --out_dir $T/o --out_file cpu$G.$K.raw --threads 16 $OPT > $T/o/c$G.$K.log 2>&1
          grep "total decode time" $T/o/c$G.$K.log | awk '{printf "%.2f\n", $5 * 1000}'
        done | best)
        ID=""
        if [ "$G" != 8 ] && [ -f $T/o/cpu8.$K.raw ]; then cmp -s $T/o/cpu8.$K.raw $T/o/cpu$G.$K.raw && ID=same || ID=DIFF; fi
        printf "  cpu %-44s %8.2f ms %s\n" "[$OPT]" "$CT" "$ID"
        [ "$G" != 8 ] && rm -f $T/o/cpu$G.$K.raw
      done <<EOF

$RG
$RG --downsampling 1 1 1
EOF
      [ "$G" != 8 ] && rm -rf $T/g$G
    done
  done
done
