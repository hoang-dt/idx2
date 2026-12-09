#!/bin/bash
# In-memory sizes / speeds (idx2Bench) of master (stream v6) vs this branch (stream v7): membench.sh <idx2Bench master> <idx2Bench unified> <out.jsonl>
# env FIELDS ("h m n s"), KS ("4,6,8,10,12,14,16,18,20"), REPS1 (3: runs per point, 1 thread), REPS16 (6: 16 threads and
# GPU), ROUNDS (2: master and unified alternate per field), T1 (1; 0: skip the 1-thread runs). Each run set starts with a
# warm-up run (dropped).
# 1 thread: core 33 (cpu12, cpu6 / cpu7); 16 threads: cores 32-47 (cpu12, cpu6 / cpu7, then the GPU modes, GPU 1 = RTX 6000 Ada)
D=/tmp/idx2bench/data; BM=$1; BU=$2; OUT=$3
KS=${KS:-4,6,8,10,12,14,16,18,20}; R1=${REPS1:-3}; R16=${REPS16:-6}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw"
run() { # <binary> <tag> <modes 1 thread> <modes 16 threads>
  [ "${T1:-1}" = 0 ] || taskset -c 33 $1 "$FILE" --ks $KS --threads 1 --reps $R1 --modes $3 --tag $2 2>&1 | grep "^@@" | cut -c4- >> $OUT
  taskset -c 32-47 $1 "$FILE" --ks $KS --threads 16 --reps $R16 --modes $4 --tag $2 2>&1 | grep "^@@" | cut -c4- >> $OUT
}
for F in ${FIELDS:-h m n s}; do
  eval FILE=\$F_$F
  for r in $(seq ${ROUNDS:-2}); do
    echo "$(date +%T) $F round $r"
    run $BM master cpu12 cpu12,gpu6
    run $BU unified cpu12,cpu7 cpu12,cpu7,gpu12,gpu7
  done
done
echo "$(date +%T) done"
