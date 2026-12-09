#!/bin/bash
# g7/wstatg.sh <field> <tol> [extra env VAR=V ...]: GPU v7 stream (bench, IDX2GPU_V7=1), then its GPU decode's per-warp
# KBfs7 statistics (IDX2GPU_V7STAT)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F=$1; E=$2; shift 2
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
env IDX2GPU_V7=1 IDX2GPU_DUMP_STREAM=$T/gs "$@" $S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench $A 1 -1 $E > /dev/null 2>&1
IDX2GPU_V7STAT=$T/wsg.csv $S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench d $T/gs.0.bin $T/o.raw 0 > /dev/null
python3 - $T/wsg.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
st = d["steps"]
print("warps %d; steps median %d max %d mean %.0f; total %d; clk per step %.0f (median warp); max clk %.3g (%.3f ms)" % (len(d), np.median(st), st.max(), st.mean(), st.sum(), np.median(d["clk"] / np.maximum(st, 1)), d["clk"].max(), d["clk"].max() / 2.5e6))
o = np.argsort(-st)[:8]
print("largest:", ", ".join("w%d %d steps %d units" % (int(d["warp"][i]), int(st[i]), int(d["units"][i])) for i in o))
PY
