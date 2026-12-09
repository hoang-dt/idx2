#!/bin/bash
# g7/estat.sh <field> <tol> [extra env VAR=V ...]: per-warp KRansEnc7 statistics of a GPU v7 encode (IDX2GPU_V7ESTAT)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/nsys7; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
F=$1; E=$2; shift 2
case $F in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
env IDX2GPU_V7=1 IDX2GPU_V7ESTAT=$T/es.csv "$@" ${BIN:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench} $A 1 -1 $E > /dev/null 2>&1
python3 - $T/es.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
ck = d["clk"]; st = d["steps"]; rd = d["rounds"]
i = int(np.argmax(ck))
print("warps %d; clk max %.3g (%.1f us at 2.5 GHz) median %.3g; setup clk median %.0f" % (len(d), ck.max(), ck.max() / 2500, np.median(ck), np.median(d["setup"])))
print("per warp median: rounds %d steps %d full %d frames %d words %d units %d; clk/step %.0f clk/round %.0f; steps/round %.2f frames/round %.1f" % (
  np.median(rd), np.median(st), np.median(d["full"]), np.median(d["frames"]), np.median(d["words"]), np.median(d["units"]),
  np.median((ck - d["setup"]) / np.maximum(st, 1)), np.median((ck - d["setup"]) / np.maximum(rd, 1)), st.sum() / rd.sum(), d["frames"].sum() / rd.sum()))
print("slowest warp %d: rounds %d steps %d full %d frames %d units %d clk %.3g setup %.0f clk/step %.0f" % (int(d["warp"][i]), rd[i], st[i], d["full"][i], d["frames"][i], d["units"][i], ck[i], d["setup"][i], (ck[i] - d["setup"][i]) / max(st[i], 1)))
PY
python3 - $T/es.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
if "ckpre" in d.dtype.names:
    i = int(np.argmax(d["clk"])); r = max(d["rounds"][i], 1)
    print("slowest warp per round: prefetch %.0f steps %.0f words %.0f other %.0f clk" % (d["ckpre"][i] / r, d["cksteps"][i] / r, d["ckwords"][i] / r, (d["clk"][i] - d["setup"][i] - d["ckpre"][i] - d["cksteps"][i] - d["ckwords"][i]) / r))
PY
