#!/bin/bash
# (bench/fast copy of Z:/idx2bench/one/sgstat.sh: paths of the srcsplit scratch tree, GPU 0 = A6000, build-gpu86)
# Per-warp KBfs7 statistics (IDX2GPU_V7STAT) of master's vs the new CPU streams on GPU 0 (A6000, build-gpu86):
# warps, the longest warp's steps and clocks, the mean, the decode time.
source /home/scratch.duongh_ent/idx2bench/srcsplit/bench/env.sh
B=/home/scratch.duongh_ent/idx2bench
M=$B/bin/idx2V7Tool-m0f9; V=$B/srcsplit/build/Source/Applications/idx2V7Tool
A=$B/srcsplit/build-gpu86/Source/Applications/idx2App
D=/tmp/idx2bench/data; W=/tmp/idx2bench/sgstat; rm -rf $W; mkdir -p $W
for P in baryon:6 baryon:8 baryon:10 nyx:8 scale:6 scale:12 miranda:6; do
  F=${P%:*}; K=${P#*:}
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    baryon) X="$D/nyx-baryondensity-[512-512-512]-Float32.raw 512 512 512 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  for T in m:$M n:$V; do
    OMP_WAIT_POLICY=passive ${T#*:} c $X $E $W/${T%%:*}.bin 16 1 > /dev/null 2>&1
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 IDX2GPU_V7STAT=$W/${T%%:*}.csv $A --decode $W/${T%%:*}.bin --gpu \
      --out_dir $W --out_file g.raw > /dev/null 2>&1
    S=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 IDX2GPU_V7REPS=20 $A --decode $W/${T%%:*}.bin --gpu \
      --out_dir $W --out_file g.raw 2>&1 | grep -o "best [0-9.]*")
    python3 -I - $W/${T%%:*}.csv "$F k$K ${T%%:*} $S ms" <<'EOF'
import sys, csv
r = list(csv.DictReader(open(sys.argv[1])))
st = [int(x["steps"]) for x in r]; ck = [int(x["clk"]) for x in r]
i = max(range(len(ck)), key=lambda j: ck[j])
print(f"{sys.argv[2]:28s} warps {len(r):5d}  steps max {max(st):6d} mean {sum(st)/len(st):8.1f}  "
      f"clk max {max(ck)/1e3:8.1f}k (warp {i}: {st[i]} steps, {r[i]['units']} units, {r[i]['frames']} frames) mean {sum(ck)/len(ck)/1e3:8.1f}k")
EOF
  done
done
rm -rf $W
