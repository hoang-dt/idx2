#!/bin/bash
# gpures.sh <idx2App> [fields] [rel tols]: progressive (v1.2) partial decodes on the GPU vs the CPU decoder.
# Per field and tolerance: v1.2 files encoded on the CPU, then decoded on the CPU (16 threads) and on the GPU with the
# same options: full, downsampled (several factors, one past the coarsest level, a separable/z axis only), region,
# region + downsampled, coarser tolerance + downsampled. Prints the output size check, max |cpu - gpu| / range and the
# times (CPU: total decode; GPU: best of 5 host (chunks) + gpu).
X=${1:-/tmp/idx2bench/srcres/build-gpucheck/Source/Applications/idx2App}
D=/tmp/idx2bench/data; T=/tmp/idx2bench/gpures
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
cmpo() { # cmpo cpu.raw gpu.raw f32|f64
  python3 -c "
import numpy as np, sys
t=np.float32 if '$3'=='f32' else np.float64
a=np.fromfile('$1',dtype=t).astype(np.float64); b=np.fromfile('$2',dtype=t).astype(np.float64)
if a.size!=b.size or a.size==0: print('SIZE MISMATCH %d %d' % (a.size, b.size)); sys.exit()
r=a.max()-a.min()
print('n %d maxdiff/range %.2e' % (a.size, np.abs(a-b).max()/(r if r>0 else 1)))"
}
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
    CTOL=$(python3 -c "print(repr(100*$E*$RANGE))")
    rm -rf $T; mkdir -p $T/o
    $X --encode "$IN" --tolerance $TOL --out_dir $T/c --threads 16 > $T/o/enc.log 2>&1 || { echo "$F $E: encode failed"; tail -3 $T/o/enc.log; continue; }
    K=0
    while read -r OPT; do
      K=$((K + 1))
      $X --decode $T/c/$NM/$FD.idx2 --out_dir $T/o --out_file c$K.raw --threads 16 $OPT > $T/o/c$K.log 2>&1 || { echo "$F $E [$OPT]: CPU decode failed: $(tail -1 $T/o/c$K.log)"; continue; }
      IDX2GPU_V12REPS=5 $X --decode $T/c/$NM/$FD.idx2 --out_dir $T/o --out_file g$K.raw --gpu $OPT > $T/o/g$K.log 2>&1 || { echo "$F $E [$OPT]: GPU decode failed: $(tail -1 $T/o/g$K.log)"; continue; }
      CT=$(grep "total decode time" $T/o/c$K.log | awk '{printf "%.1f", $5 * 1000}')
      GT=$(grep "gpu v1.2 decode" $T/o/g$K.log | sed 's/.*host (chunks) \([0-9.]*\) ms, gpu \([0-9.]*\) ms/\1 + \2/')
      printf "%-9s %s %-46s %s | cpu %s ms, gpu %s ms\n" $F $E "[$OPT]" "$(cmpo $T/o/c$K.raw $T/o/g$K.raw $TY)" "$CT" "$GT"
      rm -f $T/o/c$K.raw $T/o/g$K.raw
    done <<EOF

--downsampling 1 1 1
--downsampling 2 2 2
--downsampling 1 1 0
--downsampling 0 0 1
--downsampling 3 2 1
--downsampling 9 9 9
$RG
$RG --downsampling 1 1 1
--tolerance $CTOL --downsampling 1 1 1
EOF
  done
done
