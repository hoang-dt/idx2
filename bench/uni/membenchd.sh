#!/bin/bash
# The PR figures' data after the set-D change (only the progressive-off rows changed): membenchd.sh <idx2Bench master>
# <idx2Bench unified> <out.jsonl>. Per field, ROUNDS (5) interleaved rounds: master gpu6; unified cpu12 + cpu6 at 16
# threads (cores 32-47) and gpu12 + gpu6; in the first R1ROUNDS (2) rounds also unified cpu12 + cpu6 at 1 thread (core
# 33). env FIELDS, KS, REPS1 (3), REPS16 (6). Each run set starts with a warm-up run (dropped).
D=/tmp/idx2bench/data; BM=$1; BU=$2; OUT=$3
KS=${KS:-4,6,8,10,12,14,16,18,20}; R1=${REPS1:-3}; R16=${REPS16:-6}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw"
for F in ${FIELDS:-h m n s}; do
  eval FILE=\$F_$F
  for r in $(seq ${ROUNDS:-5}); do
    echo "$(date +%T) $F round $r"
    taskset -c 32-47 $BM "$FILE" --ks $KS --threads 16 --reps $R16 --modes gpu6 --tag master 2>&1 | grep "^@@" | cut -c4- >> $OUT
    [ $r -le ${R1ROUNDS:-2} ] && taskset -c 33 $BU "$FILE" --ks $KS --threads 1 --reps $R1 --modes cpu12,cpu6 --tag unified 2>&1 | grep "^@@" | cut -c4- >> $OUT
    taskset -c 32-47 $BU "$FILE" --ks $KS --threads 16 --reps $R16 --modes cpu12,cpu6,gpu12,gpu6 --tag unified 2>&1 | grep "^@@" | cut -c4- >> $OUT
  done
done
echo "$(date +%T) done"
