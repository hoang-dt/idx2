#!/bin/bash
# splitgput.sh <tree> [ks] [fields] [rounds] [reps]: GPU decode time of master's CPU v7 streams (bin/idx2V7Tool-m0f9,
# 64-warp minimum) vs <tree>'s (no minimum: fewer warps at low rates), both decoded by one binary
# (<tree>/build-gpu idx2App, `--decode --gpu` with IDX2GPU_V7REPS: device stream -> device array, as idx2Bench's gpu7)
# on GPU $IDX2BENCH_GPU (PCI order; marie: 1 = RTX 6000 Ada sm_89, 0 / 2 = RTX A6000 sm_86). Rounds alternate the
# order; prints per point the warps, bytes, the median over rounds of each stream's best-of-<reps> time and
# new / master. Builds idx2App in <tree>/$GB (default build-gpu, CUDA arch $ARCH, default 89; e.g. GB=build-gpu86
# ARCH=86 IDX2BENCH_GPU=0 for an A6000), incremental; never `src`.
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
T=$1; KS=${2:-"4 6 8 10 12 16 20"}; FL=${3:-"hurricane miranda nyx scale baryon"}; NR=${4:-5}; REPS=${5:-20}
B=/home/scratch.duongh_ent/idx2bench
G=$T/${GB:-build-gpu}
if [ ! -e $G/CMakeCache.txt ]; then
  cmake -S $T -B $G -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-89} \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc > $G.cmake.log 2>&1 || { tail -20 $G.cmake.log; exit 1; }
fi
cmake --build $G -j 16 --target idx2App > $G.log 2>&1 || { grep -m10 -A5 error $G.log; exit 1; }
M=$B/bin/idx2V7Tool-m0f9
V=$T/build/Source/Applications/idx2V7Tool
A=$G/Source/Applications/idx2App
D=/tmp/idx2bench/data; W=/tmp/idx2bench/splitgput; rm -rf $W; mkdir -p $W
read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 2 16 2>/dev/null)
nvidia-smi -i $IDX2BENCH_GPU --query-gpu=name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
uptime
gdec() { # <stream> -> best ms
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX2BENCH_GPU IDX2GPU_V7REPS=$REPS $A --decode $1 --gpu \
    --out_dir $W --out_file g.raw 2>&1 | grep -o "best [0-9.]*" | cut -d' ' -f2
}
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    baryon) X="$D/nyx-baryondensity-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    WM=$(IDX2V7_PROF=1 OMP_WAIT_POLICY=passive taskset -c $C16 $M c $X $E $W/m.bin 16 1 2>&1 | grep -o "warps [0-9]*" | head -1 | cut -d' ' -f2)
    WN=$(IDX2V7_PROF=1 OMP_WAIT_POLICY=passive taskset -c $C16 $V c $X $E $W/n.bin 16 1 2>&1 | grep -o "warps [0-9]*" | head -1 | cut -d' ' -f2)
    SAME=$(cmp -s $W/m.bin $W/n.bin && echo same || echo diff)
    TM=""; TN=""
    for R in $(seq 1 $NR); do
      if [ $((R % 2)) = 1 ]; then a=$(gdec $W/m.bin); b=$(gdec $W/n.bin); else b=$(gdec $W/n.bin); a=$(gdec $W/m.bin); fi
      TM="$TM $a"; TN="$TN $b"
    done
    python3 -I - "$F k$K" "$WM" "$WN" $(stat -c %s $W/m.bin) $(stat -c %s $W/n.bin) $SAME "$TM" "$TN" <<'EOF'
import sys, statistics as st
f, wm, wn, bm, bn, same = sys.argv[1:7]
tm = [float(x) for x in sys.argv[7].split()]; tn = [float(x) for x in sys.argv[8].split()]
mm, mn = st.median(tm), st.median(tn)
print(f"{f:14s} warps {wm:>5s} -> {wn:>5s}  bytes {bm:>9s} -> {bn:>9s} ({same})  gpu dec ms {mm:7.3f} -> {mn:7.3f}"
      f"  x{mn / mm:.3f}  (rounds: master {min(tm):.3f}..{max(tm):.3f}, new {min(tn):.3f}..{max(tn):.3f})")
EOF
  done
done
nvidia-smi -i $IDX2BENCH_GPU --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader
rm -rf $W
