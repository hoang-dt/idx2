#!/bin/bash
# g7/wstat.sh <field> <tol>: per-warp KBfs7 statistics (IDX2GPU_V7STAT) of the GPU decode of a CPU v7 stream, summarized
S=/home/scratch.duongh_ent/idx2bench; T=/tmp/idx2bench/nsys7
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7STAT=$T/wstat.csv
D=/tmp/idx2bench/data
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
mkdir -p $T; [ -f $T/$1.$2.bin ] || $S/srcg7/build-gpucheck/Source/Applications/idx2V7Tool c $A $2 $T/$1.$2.bin 16 1 > /dev/null 2>&1
$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench d $T/$1.$2.bin $T/o.raw 0 > /dev/null
python3 - $T/wstat.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
print("warps %d; per warp median / max: rounds %d / %d, steps %d / %d, units %d / %d, frames %d / %d" % (len(d), np.median(d["rounds"]), d["rounds"].max(), np.median(d["steps"]), d["steps"].max(), np.median(d["units"]), d["units"].max(), np.median(d["frames"]), d["frames"].max()))
print("lanes active per step %.2f; searches per step %.3f; clk per step %.0f (median warp), max clk %.3g (%.2f ms at 2.5 GHz)" % (d["act"].sum() / d["steps"].sum(), d["search"].sum() / d["steps"].sum(), np.median(d["clk"] / np.maximum(d["steps"], 1)), d["clk"].max(), d["clk"].max() / 2.5e6))
print("total steps %d; steps per round %.2f, frames per round %.2f" % (d["steps"].sum(), d["steps"].sum() / d["rounds"].sum(), d["frames"].sum() / d["rounds"].sum()))
i = np.argmax(d["clk"]); print("slowest warp", int(d["warp"][i]), "rounds", int(d["rounds"][i]), "steps", int(d["steps"][i]), "units", int(d["units"][i]), "clk/step %.0f" % (d["clk"][i] / max(d["steps"][i], 1)))
PY
