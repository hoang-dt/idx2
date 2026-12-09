#!/bin/bash
# GPU timing session of the comparison: idx2 (idx2Bench, GPU build: gpu12 = progressive on, gpu6 = progressive off)
# and cuSZ 0.19 (bench/gpu/cusz_bench.cu: lrz, spl, hicr, hitp) on the same GPU in one session, 4 fields. Input and
# output on the device, a warm-up then the best of 5; R rounds, in each round per field both codecs (the order
# rotated from round to round), each invocation pinned to the 16 idlest physical cores picked right before it (gpu12
# writes its v1.2 files from the host, 16 threads, into an in-memory store: that work is timed; cuSZ drives the GPU
# from one host thread). make_figures.py keeps, per point, the best over the rounds.
# OMP_WAIT_POLICY=passive (what idx2App sets for itself): under libgomp's default spinning policy, gpu12's host part
# stalled by ~150 ms in runs when another user's process shared a core. cuSZ does not use OpenMP.
#   bash bench/gpu/session.sh [out prefix (results/fig/gpu)]  -> <prefix>_idx2.jsonl, <prefix>_cusz.jsonl
# env: R (3 rounds), FIELDS (the 4 timed fields)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
P=${1:-$RES/fig/gpu}; mkdir -p "$(dirname $P)"
D=$IDX2BENCH_TMP/data; R=${R:-3}
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$IDX2BENCH_GPU OMP_WAIT_POLICY=passive
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv
python3 -I $REPO/bench/bench.py --stage --fields "${FIELDS// /,}" > /dev/null
uptime
raw() {
  case $1 in
    hurricane/TC) echo "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" ;;
    miranda/velocityx) echo "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64" ;;  # (cuSZ spl/hicr/hitp: f32 only)
    nyx/temperature) echo "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" ;;
    scale/T) echo "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" ;;
  esac
}
EB="1e-2 3e-3 1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6"
rm -f ${P}_idx2.jsonl ${P}_cusz.jsonl
for ((RD = 1; RD <= R; RD++)); do
  for f in $FIELDS; do
    read fn nx ny nz t <<< "$(raw $f)"
    order="idx2 cusz"; [ $((RD % 2)) = 0 ] && order="cusz idx2"
    for c in $order; do
      read C1 C16 < <(bash $REPO/bench/pick_cores.sh 2 16 2> /dev/null)
      echo "$(date +%T) [$c round $RD] $f cores $C16"
      if [ $c = idx2 ]; then
        taskset -c $C16 $BIN/idx2Bench-gpu "$D/$fn" --modes gpu12,gpu6 --ks 6,8,10,12,14,16,18,20 --reps 5 --tag idx2           | grep "^@@" | cut -c4- | sed "s/^{/{\"round\":$RD,/" >> ${P}_idx2.jsonl
      else
        taskset -c $C16 $BIN/cusz_bench "$D/$fn" $nx $ny $nz $t 5 lrz,spl,hicr,hitp $EB           | grep "^{" | sed "s#^{#{\"field\":\"$f\",\"round\":$RD,#" >> ${P}_cusz.jsonl
      fi
    done
  done
done
wc -l ${P}_idx2.jsonl ${P}_cusz.jsonl
uptime; nvidia-smi --query-gpu=index,temperature.gpu --format=csv
echo GPU_DONE
