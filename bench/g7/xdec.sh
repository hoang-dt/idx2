#!/bin/bash
# g7/xdec.sh [fields] [rel tols]: CPU v7 streams (idx2V7Tool) decoded by the CPU and by the GPU (idx2GpuBench d):
# max |cpu - gpu| / range, PSNR of both vs the input
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; W=/tmp/idx2bench/g7x; mkdir -p $W
B=${B:-$S/srcg7/build-gpucheck}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
FL=${1:-"nyx hurricane scale miranda"}; TL=${2:-"1e-2 1e-4 1e-6"}
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"; T=f4;;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32"; T=f4;;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32"; T=f4;;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64"; T=f8;;
  esac
  set -- $X
  for E in $TL; do
    $B/Source/Applications/idx2V7Tool c $X $E $W/s.bin 16 1 > $W/c.json 2>/dev/null
    $B/Source/Applications/idx2V7Tool d $W/s.bin $W/cpu.raw 16 > /dev/null 2>&1
    IDX2GPU_V7CHECK=1 $B/Source/Cuda/idx2GpuBench d $W/s.bin $W/gpu.raw ${REPS:-3} > $W/g.json 2> $W/g.err
    python3 - $1 $T $W/cpu.raw $W/gpu.raw $F $E $W/c.json $W/g.json $W/g.err <<'PY'
import sys, json, numpy as np
src, t, a, b, f, e, cj, gj, ge = sys.argv[1:10]
x = np.fromfile(src, dtype=t).astype(np.float64)
try:
    g = json.load(open(gj)); gd = g["dec_gbs"]
except Exception:
    print("%-10s %s GPU FAILED: %s" % (f, e, open(ge).read().strip()[:300])); sys.exit(0)
c = np.fromfile(a, dtype=t).astype(np.float64); d = np.fromfile(b, dtype=t).astype(np.float64)
r = x.max() - x.min()
def psnr(y): return 20 * np.log10(r / np.sqrt(np.mean((y - x) ** 2)))
cj = json.load(open(cj))
print("%-10s %s bytes %10d | max|cpu-gpu|/range %.2e | psnr cpu %.3f gpu %.3f | gpu dec %.1f GB/s" % (f, e, g["bytes"], np.max(np.abs(c - d)) / r, psnr(c), psnr(d), gd))
PY
  done
done
