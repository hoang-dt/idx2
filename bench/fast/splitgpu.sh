#!/bin/bash
# splitgpu.sh <tree> [ks] [fields]: CPU v7 streams of <tree> (no warp floor: few warps at low rates) decoded on the GPU.
# Builds <tree>/build-gpu (idx2App, CUDA, sm_89; never `src`), encodes with <tree>/build's idx2V7Tool, decodes with
# idx2V7Tool (16 threads) and with `idx2App --decode --gpu` (GPU 1 = RTX 6000 Ada), prints the warps, bytes and both
# PSNRs (the GPU's inverse transform is not bit-identical to the CPU's: PSNR within ~0.001 dB).
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
T=$1; KS=${2:-"4 6 8 12 16"}; FL=${3:-"hurricane miranda nyx scale baryon"}
B=/home/scratch.duongh_ent/idx2bench
G=$T/build-gpu
if [ ! -e $G/Source/Applications/idx2App ]; then
  cmake -S $T -B $G -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc > $G.cmake.log 2>&1 || { tail -20 $G.cmake.log; exit 1; }
  cmake --build $G -j 16 --target idx2App > $G.log 2>&1 || { grep -m10 -A5 error $G.log; exit 1; }
fi
V=$T/build/Source/Applications/idx2V7Tool
A=$G/Source/Applications/idx2App
D=/tmp/idx2bench/data; W=/tmp/idx2bench/splitgpu; rm -rf $W; mkdir -p $W
read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 2 16 2>/dev/null)
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    baryon) X="$D/nyx-baryondensity-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  set -- $X
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    NW=$(IDX2V7_PROF=1 OMP_WAIT_POLICY=passive taskset -c $C16 $V c $X $E $W/s.bin 16 1 2>&1 | grep -o "warps [0-9]*" | head -1)
    OMP_WAIT_POLICY=passive taskset -c $C16 $V d $W/s.bin $W/c.raw 16 > /dev/null 2>&1
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX2BENCH_GPU $A --decode $W/s.bin --gpu --out_dir $W \
      --out_file g.raw > $W/g.log 2>&1 || { echo "$F k$K GPU DECODE FAILED"; tail -3 $W/g.log; continue; }
    python3 -I - "$1" $5 $W/c.raw $W/g.raw "$F k$K $NW bytes $(stat -c %s $W/s.bin)" <<'EOF'
import sys
import numpy as np
t = np.float64 if sys.argv[2] == "f64" else np.float32
o = np.fromfile(sys.argv[1], dtype=t).astype(np.float64)
r = o.max() - o.min()
def psnr(p):
    d = np.fromfile(p, dtype=t).astype(np.float64)
    if d.size != o.size:
        return float("nan")
    return 20 * np.log10(r) - 10 * np.log10(np.mean((d - o) ** 2))
c, g = psnr(sys.argv[3]), psnr(sys.argv[4])
print(f"{sys.argv[5]} | psnr cpu {c:.4f} gpu {g:.4f} diff {g - c:+.4f}" + ("" if abs(g - c) < 0.01 else "  MISMATCH"))
EOF
  done
done
rm -rf $W
