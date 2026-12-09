#!/bin/bash
# g7/rstat.sh <field> <tol> [env VAR=V,...]: per record-warp KRecord7 statistics of a GPU v7 encode (IDX2GPU_V7RSTAT)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_V7=1 IDX2GPU_V7RSTAT=$T/rs.csv
[ -n "$3" ] && export $(echo $3 | tr , ' ')
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench} $A 1 -1 $2 > /dev/null 2>&1
python3 - $T/rs.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
tot = d["setup"] + d["loop"] + d["flush"]
print("warps %d; clk (2.5 GHz us): setup median %.1f max %.1f | loop median %.1f max %.1f | flush median %.1f max %.1f | total max %.1f" % (
  len(d), np.median(d["setup"]) / 2500, d["setup"].max() / 2500, np.median(d["loop"]) / 2500, d["loop"].max() / 2500,
  np.median(d["flush"]) / 2500, d["flush"].max() / 2500, tot.max() / 2500))
i = int(np.argmax(d["maxclk"]))
print("units per warp median %d max %d; frames per warp median %d max %d; slowest unit %.1f us, %d frames (%.0f clk/frame)" % (
  np.median(d["units"]), d["units"].max(), np.median(d["frames"]), d["frames"].max(), d["maxclk"][i] / 2500, d["maxframes"][i], d["maxclk"][i] / max(d["maxframes"][i], 1)))
j = int(np.argmax(d["loop"]))
print("longest loop: warp %d, %d units, %d frames, %.1f us" % (int(d["warp"][j]), d["units"][j], d["frames"][j], d["loop"][j] / 2500))
PY
