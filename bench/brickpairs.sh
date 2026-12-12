#!/bin/bash
# brickpairs.sh <idx2App new> <idx2App old> [fields] [rel tols] [old groups] [gpu]: the brick pair layout (the new
# build's v1.2 chunks) against the older layout of brick groups (a build with `--encode --brick_group G`, e.g. d2def42;
# default groups 8 2 1; 8 was its default). Per variant: the files' total size, and decode times, each build decoding
# its own files:
#   GPU (best of 5): host (chunks) + gpu ms, and the KDecode12 kernel alone (IDX2GPU_V12PROF), for full, downsampled
#   (1 1 1, 2 2 2, the coarsest level) and region decodes;
#   CPU (16 threads, best of 3; not with a 6th argument "gpu"): full and region decodes.
# Every output must be byte-identical to the old build's groups of 8 (the brick streams are the same; only the chunk
# layout differs). Also: the pairs files decoded on 1 CPU thread (full), and encoded on the GPU (decoded on both,
# against the old build's GPU-encoded groups of 8).
X=${1:?new idx2App}; O=${2:?old idx2App}
D=/tmp/idx2bench/data; T=/tmp/idx2bench/bpairs
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
best() { sort -g | head -1; }
for F in ${3:-nyx hurricane scale miranda}; do
  case $F in
    nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; NM=nyx; FD=temperature; TY=f32; RG="--first 100 37 200 --last 355 300 419";;
    hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; NM=hurricane; FD=TC; TY=f32; RG="--first 33 100 10 --last 400 333 77";;
    scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; NM=scale; FD=T; TY=f32; RG="--first 300 5 20 --last 1100 700 90";;
    miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; NM=miranda; FD=velocityx; TY=f64; RG="--first 50 100 30 --last 149 179 99";;
  esac
  RANGE=$(python3 -c "import numpy as np; a=np.fromfile('$IN',dtype=np.float32 if '$TY'=='f32' else np.float64); print(repr(float(a.max())-float(a.min())))")
  for E in ${4:-1e-4}; do
    TOL=$(python3 -c "print(repr($E*$RANGE))")
    rm -rf $T; mkdir -p $T/o
    for V in $(for G in ${5:-8 2 1}; do echo g$G; done) pairs; do
      if [ $V = pairs ]; then B=$X; EO=""; else B=$O; EO="--brick_group ${V#g}"; fi
      $B --encode "$IN" --tolerance $TOL --out_dir $T/$V $EO --threads 16 > $T/o/enc$V.log 2>&1 ||
        { echo "$F $E $V: encode failed"; tail -3 $T/o/enc$V.log; continue; }
      if [ $V = pairs ]; then grep -q "(brick-pairs 1)" $T/$V/$NM/$FD.idx2 || echo "$F $E $V: no (brick-pairs 1) in the metadata"; fi
      SZ=$(du -sb $T/$V | awk '{print $1}')
      printf "%-9s %s %-5s bytes %10d\n" $F $E $V $SZ
      K=0
      while read -r OPT; do
        K=$((K + 1))
        IDX2GPU_V12PROF=1 IDX2GPU_V12REPS=5 $B --decode $T/$V/$NM/$FD.idx2 --out_dir $T/o --out_file gpu$V.$K.raw --gpu $OPT \
          > $T/o/g$V.$K.log 2>&1 || { echo "  [$OPT] GPU decode failed: $(tail -1 $T/o/g$V.$K.log)"; continue; }
        HG=$(grep "gpu v1.2 decode" $T/o/g$V.$K.log | sed 's/.*host (chunks) \([0-9.]*\) ms, gpu \([0-9.]*\) ms/\1 \2/')
        KD=$(grep "KDecode12" $T/o/g$V.$K.log | sed 's/.*KDecode12 \([0-9.]*\) ms.*/\1/' | best)
        NT=$(grep "KDecode12" $T/o/g$V.$K.log | head -1 | sed 's/.*(\([0-9]*\) + \([0-9]*\) tasks.*/\1+\2/')
        ID=""
        if [ $V != g8 ] && [ -f $T/o/gpug8.$K.raw ]; then cmp -s $T/o/gpug8.$K.raw $T/o/gpu$V.$K.raw && ID=same || ID=DIFF; fi
        printf "  gpu %-44s host %7.2f gpu %7.2f  KDecode12 %7.3f ms  tasks %-11s %s\n" "[$OPT]" $HG "$KD" "$NT" "$ID"
        [ $V != g8 ] && rm -f $T/o/gpu$V.$K.raw
      done <<EOF

--downsampling 1 1 1
--downsampling 2 2 2
--downsampling 9 9 9
$RG
$RG --downsampling 1 1 1
EOF
      K=0
      [ "$6" = gpu ] || while read -r OPT; do
        K=$((K + 1))
        CT=$(for R in 1 2 3; do
          $B --decode $T/$V/$NM/$FD.idx2 --out_dir $T/o --out_file cpu$V.$K.raw --threads 16 $OPT > $T/o/c$V.$K.log 2>&1
          grep "total decode time" $T/o/c$V.$K.log | awk '{printf "%.2f\n", $5 * 1000}'
        done | best)
        ID=""
        if [ $V != g8 ] && [ -f $T/o/cpug8.$K.raw ]; then cmp -s $T/o/cpug8.$K.raw $T/o/cpu$V.$K.raw && ID=same || ID=DIFF; fi
        printf "  cpu %-44s %8.2f ms %s\n" "[$OPT]" "$CT" "$ID"
        [ $V != g8 ] && rm -f $T/o/cpu$V.$K.raw
      done <<EOF

$RG
$RG --downsampling 1 1 1
EOF
      if [ $V = pairs ]; then
        $B --decode $T/$V/$NM/$FD.idx2 --out_dir $T/o --out_file cpu1t.raw --threads 1 > $T/o/c1t.log 2>&1
        [ -f $T/o/cpug8.1.raw ] && { cmp -s $T/o/cpug8.1.raw $T/o/cpu1t.raw && echo "  cpu 1 thread: same" || echo "  cpu 1 thread: DIFF"; }
        # GPU encodes: the new build's pairs and the old build's groups of 8, each decoded by its build on both sides
        for W in old new; do
          if [ $W = new ]; then BB=$X; EO=""; else BB=$O; EO="--brick_group 8"; fi
          $BB --encode "$IN" --tolerance $TOL --out_dir $T/genc$W --gpu $EO > $T/o/genc$W.log 2>&1 || { echo "  GPU encode ($W) failed"; continue; }
          $BB --decode $T/genc$W/$NM/$FD.idx2 --out_dir $T/o --out_file genc$W.cpu.raw --threads 16 > /dev/null 2>&1
          $BB --decode $T/genc$W/$NM/$FD.idx2 --out_dir $T/o --out_file genc$W.gpu.raw --gpu > /dev/null 2>&1
          printf "  gpu encode (%s): bytes %10d\n" $W $(du -sb $T/genc$W | awk '{print $1}')
        done
        for S in cpu gpu; do
          cmp -s $T/o/gencold.$S.raw $T/o/gencnew.$S.raw && echo "  gpu-encoded, $S decode: same as the old build's" || echo "  gpu-encoded, $S decode: DIFF"
        done
        rm -rf $T/gencold $T/gencnew $T/o/genc*.raw $T/o/cpu1t.raw
      fi
      [ $V != g8 ] && [ $V != pairs ] && rm -rf $T/$V
    done
  done
done
