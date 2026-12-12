#!/bin/bash
# bgprof.sh <idx2App> [field] [rel tol] [groups] [decode options]: where the GPU v1.2 decode time goes per --brick_group
# (IDX2GPU_V12PROF: the host job's phases, then KDecode12 / inverse; 5 repetitions, the last printed).
X=${1:-/tmp/idx2bench/srcres/build-gpucheck/Source/Applications/idx2App}
D=/tmp/idx2bench/data; T=/tmp/idx2bench/bgprof
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F=${2:-nyx}
case $F in
  nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; NM=nyx; FD=temperature; TY=f32;;
  hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; NM=hurricane; FD=TC; TY=f32;;
  scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; NM=scale; FD=T; TY=f32;;
  miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; NM=miranda; FD=velocityx; TY=f64;;
esac
E=${3:-1e-4}
RANGE=$(python3 -c "import numpy as np; a=np.fromfile('$IN',dtype=np.float32 if '$TY'=='f32' else np.float64); print(repr(float(a.max())-float(a.min())))")
TOL=$(python3 -c "print(repr($E*$RANGE))")
mkdir -p $T/o
for G in ${4:-8 2 1}; do
  [ -f $T/$F$E/g$G/$NM/$FD.idx2 ] ||
    $X --encode "$IN" --tolerance $TOL --out_dir $T/$F$E/g$G --brick_group $G --threads 16 > $T/o/enc.log 2>&1 || { echo "encode failed"; exit 1; }
  IDX2GPU_V12PROF=1 IDX2GPU_V12REPS=5 $X --decode $T/$F$E/g$G/$NM/$FD.idx2 --out_dir $T/o --out_file d.raw --gpu $5 > $T/o/d.log 2>&1
  echo "== $F $E g$G [$5]"
  grep -E "v12job|v12dec|gpu v1.2 decode" $T/o/d.log | tail -3
done
