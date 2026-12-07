#!/bin/bash
# GPU timing session of the comparison: idx2 (idx2Bench, GPU build: gpu12 = progressive on, gpu6 = progressive off;
# 2 passes, the second a run-to-run check) and cuSZ 0.19 (bench/gpu/cusz_bench.cu: lrz, spl, hicr, hitp) on the same
# GPU in one session, 4 fields. Input and output on the device, a warm-up then the best of 5. gpu12 writes its v1.2
# files from the host (16 threads, pinned to the 16 idlest cores) into an in-memory store: that work is timed.
# OMP_WAIT_POLICY=passive: under libgomp's default spinning policy, gpu12's host part stalled by ~150 ms in runs
# when another user's process shared a core.
#   bash bench/gpu/session.sh [out prefix (results/fig/gpu)]  -> <prefix>_idx2.jsonl, _idx2_b.jsonl, _cusz.jsonl
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
P=${1:-$RES/fig/gpu}; mkdir -p "$(dirname $P)"
D=$IDX2BENCH_TMP/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX2BENCH_GPU OMP_WAIT_POLICY=passive
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv
python3 -I $REPO/bench/bench.py --stage --fields hurricane/TC,miranda/velocityx,nyx/temperature,scale/T > /dev/null
read C1 C16 < <(bash $REPO/bench/pick_cores.sh 5 16 2> /dev/null)
echo "host cores $C16"; uptime
F="hurricane-TC-[500-500-100]-Float32.raw miranda-velocityx-[384-384-256]-Float64.raw
   nyx-temperature-[512-512-512]-Float32.raw scale-T-[1200-1200-98]-Float32.raw"
idx2() {
  rm -f $1
  for f in $F; do
    taskset -c $C16 $BIN/idx2Bench-gpu "$D/$f" --modes gpu12,gpu6 --ks 6,8,10,12,14,16,18,20 --reps 5 --tag idx2 \
      | grep "^@@" | cut -c4- >> $1
  done
  wc -l $1
}
cusz() {
  rm -f $1
  local EB="1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6"
  c() { taskset -c $C16 $BIN/cusz_bench "$D/$1" $2 $3 $4 $5 5 lrz,spl,hicr,hitp $EB | sed "s#^{#{\"field\":\"$6\",#" >> $O; }
  O=$1
  c "hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane/TC
  c "nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx/temperature
  c "scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale/T
  c "miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda/velocityx  # (spl/hicr/hitp: f32 only)
  wc -l $1
}
idx2 ${P}_idx2.jsonl
cusz ${P}_cusz.jsonl
idx2 ${P}_idx2_b.jsonl
uptime; nvidia-smi --query-gpu=index,temperature.gpu --format=csv
echo GPU_DONE
