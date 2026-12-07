#!/bin/bash
# CPU timing session: every codec timed in memory under the same rules (cb_common.h; idx2 by idx2Bench, which follows
# them too): the input read before timing, streams and decoded samples in memory, a warm-up then REPS timed runs
# (best and median), every process pinned with taskset, the same environment (each library's defaults: no
# OMP_WAIT_POLICY, default allocator). Interleaved per field (drift hits every codec alike): the 1-thread runs on one
# core, then the 16-thread runs on 16 cores. Points as the earlier speed runs: idx2 / SZ3 / MGARD at 2^-8, 2^-12,
# 2^-16, 2^-20 of the value range, SZx at 1e-2 .. 1e-5 of the range, SPERR / tthresh at PSNR 60, 80, 100, 120.
#   bash bench/cbench/speed.sh <out jsonl>      (run alone on the machine; ~2.5 h; paths: bench/env.sh)
# env: FIELDS, REPS (3), C1 / C16 (default: pick_cores.sh), X (idx2Bench, CPU-only build: $BIN/idx2Bench-cpu),
#      ROUNDB (1: idx2 again at the end, tag idx2B, run-to-run check), T1 / T16 (1: do the 1- / 16-thread runs),
#      OMP_WAIT_POLICY (passed to every process; recorded in each row as "omp"). The OpenMP wait policy matters at
#      16 threads on shared marie (idx2App re-execs itself with passive; libgomp's default spins): time the 16-thread
#      runs under both (`T1=0 ROUNDB=0 OMP_WAIT_POLICY=passive bash speed.sh <out>`) and give each codec its faster
#      policy (bench/export_csv.py).
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
B=$BIN; X=${X:-$BIN/idx2Bench-cpu}; D=$IDX2BENCH_TMP/data
O=$1; REPS=${REPS:-3}; ROUNDB=${ROUNDB:-1}; T1=${T1:-1}; T16=${T16:-1}; OMP=${OMP_WAIT_POLICY:-default}
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
python3 -I $REPO/bench/bench.py --stage --fields "${FIELDS// /,}" > /dev/null  # (copies to $D, once)
if [ -z "$C1" ]; then read C1 C16 < <(bash $REPO/bench/pick_cores.sh 5 16); fi
echo "C1=$C1 C16=$C16 REPS=$REPS X=$X OMP_WAIT_POLICY=$OMP"; uptime
echo "{\"session\":\"$(date -Is)\",\"c1\":\"$C1\",\"c16\":\"$C16\",\"reps\":$REPS,\"omp\":\"$OMP\",\"host\":\"$(hostname)\"}" >> $O.info
P2=0.00390625,0.000244140625,1.52587890625e-05,9.5367431640625e-07
PS=60,80,100,120
raw() {
  case $1 in
    hurricane/TC) echo "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" ;;
    miranda/velocityx) echo "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64" ;;
    nyx/temperature) echo "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" ;;
    scale/T) echo "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" ;;
  esac
}
r() { # cores threads tag cmd...
  local c=$1 t=$2 tag=$3; shift 3
  echo "$(date +%T) [$tag] $(basename $1) ${*:2}"
  OMP_NUM_THREADS=$t taskset -c $c "$@" | grep "^@@ " | cut -c4- | sed "s/^{/{\"run\":\"$tag\",\"omp\":\"$OMP\",/" >> $O
}
idx2() { # cores threads tag file
  r $1 $2 $3 $X $D/$4 --modes cpu12,cpu6 --ks 8,12,16,20 --threads $2 --reps $REPS --tag idx2
}
for f in $FIELDS; do
  read fn nx ny nz t <<< "$(raw $f)"
  a="$D/$fn $nx $ny $nz $t --field $f --reps $REPS"
  if [ "$T1" = 1 ]; then
    idx2 $C1 1 idx2-1t "$fn"
    r $C1 1 v10-1t $B/idx2BenchV10 $a --param tol --values $P2 --rel 1 --threads 1
    r $C1 1 szx-1t $B/cb_szx $a --param eb --values 1e-2,1e-3,1e-4,1e-5 --rel 1 --fast-mode 2 --threads 1
    r $C1 1 sz3-1t $B/cb_sz3 $a --param eb --values $P2 --rel 1 --threads 1
    r $C1 1 sperr-1t $B/cb_sperr $a --param psnr --values $PS --threads 1
    r $C1 1 mgard-1t $B/cb_mgard $a --param tol --values $P2 --rel 1 --threads 1
    r $C1 1 tthresh-1t $B/cb_tthresh $a --param psnr --values $PS --threads 1
  fi
  if [ "$T16" = 1 ]; then
    idx2 $C16 16 idx2-16t "$fn"
    r $C16 16 szx-16t $B/cb_szx $a --param eb --values 1e-2,1e-3,1e-4,1e-5 --rel 1 --fast-mode 3 --threads 16
    r $C16 16 sperr-16t $B/cb_sperr $a --param psnr --values $PS --threads 16
    r $C16 16 tthresh-16t $B/cb_tthresh $a --param psnr --values $PS --threads 16
  fi
  uptime
done
if [ "$ROUNDB" = 1 ]; then
  for f in $FIELDS; do
    read fn nx ny nz t <<< "$(raw $f)"
    idx2 $C1 1 idx2B-1t "$fn"
    idx2 $C16 16 idx2B-16t "$fn"
  done
fi
uptime; wc -l $O; echo SPEED_DONE
