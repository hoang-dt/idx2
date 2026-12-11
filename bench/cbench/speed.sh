#!/bin/bash
# CPU timing session: every codec timed in memory under the same rules (cb_common.h; idx2 by idx2Bench, which follows
# them too): the input read before timing, streams and decoded samples in memory, a warm-up then REPS timed runs
# (best and median), every process pinned with taskset, the same environment (each library's defaults, default
# allocator). Points as the earlier speed runs: idx2 / SZ3 / MGARD at 2^-8, 2^-12, 2^-16, 2^-20 of the value range,
# SZx at 1e-2 .. 1e-5 of the range, SPERR / tthresh at PSNR 60, 80, 100, 120.
# - 1 thread: per field, every codec in turn on the idlest core (picked at the start).
# - 16 threads (idx2, SZx in its OpenMP mode, SPERR, tthresh; SZ3, MGARD and the original idx2 are single-threaded):
#   R16 rounds; in each round, per field, every codec under each OpenMP setting of POLS16, on the 16 idlest physical
#   cores picked right before each invocation (other users' jobs come and go: a busy core holds up a whole parallel
#   loop), the codec and setting orders rotated from round to round. A setting is a wait policy (default: libgomp's
#   spins, which idx2 switches to passive; passive) with an optional thread binding "+<OMP_PROC_BIND value>":
#   "passive+close" = OMP_WAIT_POLICY=passive OMP_PROC_BIND=close. With as many threads as cores in the taskset,
#   unbound threads woken from passive waits are often stacked two on a core for a while: binding made 16-thread
#   decodes x0.65..0.90 for SZx and idx2 alike (homer), so every codec runs bound and unbound (idx2's v7 decoder pins
#   its threads itself unless OMP_PROC_BIND is set: the "+close" settings give the other codecs the same). idx2
#   progressive on is 2-4x slower bound: its brick pool (BS::thread_pool, std::threads) is created after libgomp
#   bound the main thread to one CPU and inherits that mask (all workers on one core); its unbound settings win.
#   bench/export_csv.py keeps, per codec, setting and point, the best over the rounds, then each codec's fastest
#   setting (speed_policy.json).
#   bash bench/cbench/speed.sh <out jsonl>      (run alone on the machine; ~1.5 h + ~2.4 h per 16-thread round with
#   the 4 default settings)
# env: FIELDS, REPS (3), R16 (3), POLS16 ("default passive default+close passive+close"), C1 (default:
#      pick_cores.sh), X (idx2Bench, CPU-only build: $BIN/idx2Bench-cpu), T1 / T16 (1: do the 1- / 16-thread runs),
#      ROUNDB (1: idx2 again at the end on the 1-thread core, tag idx2B, run-to-run check). Each row records "omp"
#      (the setting) and "round".
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
B=$BIN; X=${X:-$BIN/idx2Bench-cpu}; D=$IDX2BENCH_TMP/data
O=$1; REPS=${REPS:-3}; ROUNDB=${ROUNDB:-1}; T1=${T1:-1}; T16=${T16:-1}; R16=${R16:-3}
POLS16=${POLS16:-"default passive default+close passive+close"}
FIELDS=${FIELDS:-"hurricane/TC miranda/velocityx nyx/temperature scale/T"}
unset OMP_WAIT_POLICY OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
python3 -I $REPO/bench/bench.py --stage --fields "${FIELDS// /,}" > /dev/null  # (copies to $D, once)
if [ -z "$C1" ]; then read C1 C16 < <(bash $REPO/bench/pick_cores.sh 5 16); fi
echo "C1=$C1 REPS=$REPS R16=$R16 POLS16=$POLS16 X=$X"; uptime
echo "{\"session\":\"$(date -Is)\",\"c1\":\"$C1\",\"reps\":$REPS,\"r16\":$R16,\"pols16\":\"$POLS16\",\"host\":\"$(hostname)\"}" >> $O.info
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
OMP=default; RD=1
r() { # cores threads tag cmd...   (OMP: the OpenMP setting, policy[+binding]; RD: the round)
  local c=$1 t=$2 tag=$3; shift 3
  local wp=${OMP%%+*} bind=""; [ "$OMP" != "$wp" ] && bind=${OMP#*+}
  local pol=(env -u OMP_WAIT_POLICY -u OMP_PROC_BIND); [ "$wp" = default ] || pol+=(OMP_WAIT_POLICY=$wp)
  [ -n "$bind" ] && pol+=(OMP_PROC_BIND=$bind)
  echo "$(date +%T) [$tag omp=$OMP round=$RD] cores $c: $(basename $1) ${*:2}"
  "${pol[@]}" OMP_NUM_THREADS=$t taskset -c $c "$@" | grep "^@@ " | cut -c4-     | sed "s/^{/{\"run\":\"$tag\",\"omp\":\"$OMP\",\"round\":$RD,/" >> $O
}
idx2() { # cores threads tag file
  r $1 $2 $3 $X $D/$4 --modes cpu12,cpu7 --ks 8,12,16,20 --threads $2 --reps $REPS --tag idx2
}
rot() { # rotate: rot <n> words...
  local n=$1; shift; local a=("$@") k
  for ((k = 0; k < ${#a[@]}; k++)); do echo -n "${a[$(( (k + n) % ${#a[@]} ))]} "; done
}
run16() { # codec: one 16-thread invocation on the 16 idlest physical cores now
  local c a1
  read a1 c < <(bash $REPO/bench/pick_cores.sh 2 16 2> /dev/null)
  case $1 in
    idx2) idx2 $c 16 idx2-16t "$fn" ;;
    szx) r $c 16 szx-16t $B/cb_szx $a --param eb --values 1e-2,1e-3,1e-4,1e-5 --rel 1 --fast-mode 4 --threads 16 ;;
    sperr) r $c 16 sperr-16t $B/cb_sperr $a --param psnr --values $PS --threads 16 ;;
    tthresh) r $c 16 tthresh-16t $B/cb_tthresh $a --param psnr --values $PS --threads 16 ;;
  esac
}
if [ "$T1" = 1 ]; then
  for f in $FIELDS; do
    read fn nx ny nz t <<< "$(raw $f)"
    a="$D/$fn $nx $ny $nz $t --field $f --reps $REPS"
    idx2 $C1 1 idx2-1t "$fn"
    r $C1 1 v10-1t $B/idx2BenchV10 $a --param tol --values $P2 --rel 1 --threads 1
    r $C1 1 szx-1t $B/cb_szx $a --param eb --values 1e-2,1e-3,1e-4,1e-5 --rel 1 --fast-mode 2 --threads 1
    r $C1 1 sz3-1t $B/cb_sz3 $a --param eb --values $P2 --rel 1 --threads 1
    r $C1 1 sperr-1t $B/cb_sperr $a --param psnr --values $PS --threads 1
    r $C1 1 mgard-1t $B/cb_mgard $a --param tol --values $P2 --rel 1 --threads 1
    r $C1 1 tthresh-1t $B/cb_tthresh $a --param psnr --values $PS --threads 1
    uptime
  done
fi
if [ "$T16" = 1 ]; then
  for ((RD = 1; RD <= R16; RD++)); do
    for f in $FIELDS; do
      read fn nx ny nz t <<< "$(raw $f)"
      a="$D/$fn $nx $ny $nz $t --field $f --reps $REPS"
      for c in $(rot $((RD - 1)) idx2 szx sperr tthresh); do
        for OMP in $(rot $((RD - 1)) $POLS16); do
          run16 $c
        done
      done
      uptime
    done
  done
  OMP=default; RD=1
fi
if [ "$ROUNDB" = 1 ]; then
  for f in $FIELDS; do
    read fn nx ny nz t <<< "$(raw $f)"
    idx2 $C1 1 idx2B-1t "$fn"
  done
fi
uptime; wc -l $O; echo SPEED_DONE
