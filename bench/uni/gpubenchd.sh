#!/bin/bash
# GPU stream only (gpu6) of the in-memory benchmark: master v5 vs this branch, interleaved rounds, the branch's run
# with env ENVU (e.g. "IDX2GPU_BFS_WPB=8"): gpubenchd.sh <idx2Bench master> <idx2Bench unified> <out.jsonl>
# (env FIELDS, KS, REPS16 (6), ROUNDS (5)); summary: python3 bench/uni/gpusum.py <out.jsonl>
D=/tmp/idx2bench/data; BM=$1; BU=$2; OUT=$3
KS=${KS:-4,6,8,10,12,14,16,18,20}; R=${REPS16:-6}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw"
for F in ${FIELDS:-h m n s}; do
  eval FILE=\$F_$F
  for r in $(seq ${ROUNDS:-5}); do
    echo "$(date +%T) $F round $r"
    taskset -c 32-47 $BM "$FILE" --ks $KS --threads 16 --reps $R --modes gpu6 --tag master 2>&1 | grep "^@@" | cut -c4- >> $OUT
    env $ENVU taskset -c 32-47 $BU "$FILE" --ks $KS --threads 16 --reps $R --modes gpu6 --tag unified 2>&1 | grep "^@@" | cut -c4- >> $OUT
  done
done
echo "$(date +%T) done"
