#!/bin/bash
# g7/enc.sh [fields] [tols]: GPU v7 streams (IDX2GPU_V7=1): the bench (GPU encode + decode: bytes, PSNR, GB/s), then the
# stream decoded by the CPU v7 decoder (idx2V7Tool d): PSNR and max |cpu - gpu| / range
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; W=/tmp/idx2bench/g7e; mkdir -p $W
B=${B:-$S/srcg7/build-gpucheck}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=1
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
    rm -f $W/s.0.bin $W/g.0.raw
    IDX2GPU_DUMP_STREAM=$W/s IDX2GPU_DUMP=$W/g $B/Source/Cuda/idx2GpuBench $X ${REPS:-2} -1 $E > $W/b.json 2> $W/b.err
    timeout 300 $B/Source/Applications/idx2V7Tool d $W/s.0.bin $W/cpu.raw 16 > $W/c.txt 2>&1
    python3 - $1 $T $W/cpu.raw $W/g.0.raw $F $E $W/b.json $W/c.txt $W/b.err <<'PY'
import sys, json, os, numpy as np
src, t, a, b, f, e, bj, ct, be = sys.argv[1:10]
x = np.fromfile(src, dtype=t).astype(np.float64); r = x.max() - x.min()
try:
    j = json.loads([l for l in open(bj) if l.startswith("{")][0])
except Exception:
    print("%-10s %s GPU bench failed: %s" % (f, e, open(be).read().strip()[-300:])); sys.exit(0)
if "error" in j:
    print("%-10s %s GPU error: %s" % (f, e, j["error"])); sys.exit(0)
def psnr(y): return 20 * np.log10(r / np.sqrt(np.mean((y - x) ** 2)))
g = np.fromfile(b, dtype=t).astype(np.float64)
cs = "CPU decode FAILED: " + open(ct).read().strip()[-200:]
if os.path.exists(a) and os.path.getsize(a) == x.size * np.dtype(t).itemsize:
    c = np.fromfile(a, dtype=t).astype(np.float64)
    cs = "cpu psnr %.3f max|cpu-gpu|/range %.2e" % (psnr(c), np.max(np.abs(c - g)) / r)
print("%-10s %s bytes %10d psnr %.3f enc %.1f dec %.1f GB/s | %s" % (f, e, j["bytes"], j["psnr"], j["enc_gbs"], j["dec_gbs"], cs))
PY
    rm -f $W/cpu.raw
  done
done
