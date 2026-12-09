#!/bin/bash
# g7/wstat6.sh <field> <tol>: GPU v6 per-warp statistics (master build, IDX2GPU_WARPSTAT): steps, decoder clocks per step
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=${B:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench}
case $1 in
  nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
IDX2GPU_WARPSTAT=/tmp/idx2bench/ws6.csv $B $A 1 -1 $2 > /dev/null
python3 - /tmp/idx2bench/ws6.csv <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
st = d["steps"]; ck = d["dec_clk"]
print("v6 warps %d; steps median / max %d / %d; symbols median %d; dec clk per step %.0f (median warp); max dec clk %.3g (%.2f ms); total steps %d" % (len(d), np.median(st), st.max(), np.median(d["symbols"]), np.median(ck / np.maximum(st, 1)), ck.max(), ck.max() / 2.5e6, st.sum()))
PY
