#!/bin/bash
# splitid.sh <new idx2V7Tool> [ref idx2V7Tool] [ks] [fields]: decoder identity for the split value placement
# (progress_v7_dec_split.md). Streams: the ref encoder's (master: 64-warp floor) and the new encoder's (no floor, warps
# cut on symbols at low rates). Each stream decoded by the ref and by the new tool at 1, 8 and 16 threads: identical
# bytes at each thread count? (Below 4 threads the separable Z is one final sweep: the last bits differ from a
# 16-thread decode, so compare at the same count.) Also prints the stream sizes and whether the new stream equals the
# ref's with WOV_MIN=1 (srcwarp ref only: no floor, unscaled cut; informational).
B=/home/scratch.duongh_ent/idx2bench
T=$1; R=${2:-$B/bin/idx2V7Tool-m0f9}; KS=${3:-"4 6 8 10 12 16 20"}; FL=${4:-"hurricane miranda nyx scale baryon"}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/splitid; mkdir -p $W
read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 2 16 2>/dev/null)
C8=$(echo $C16 | cut -d, -f1-8)
run() { # cores threads cmd...
  local c=$1 t=$2; shift 2
  OMP_WAIT_POLICY=passive OMP_NUM_THREADS=$t taskset -c $c "$@" > /dev/null 2>&1
}
NF=0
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
    run $C16 16 $R c $X $E $W/s64.bin 16 1
    WOV_MIN=1 run $C16 16 $R c $X $E $W/s1.bin 16 1
    run $C16 16 $T c $X $E $W/sn.bin 16 1
    cmp -s $W/s1.bin $W/sn.bin && SE=same || SE=differs
    L="$F k$K bytes master $(stat -c %s $W/s64.bin) nofloor $(stat -c %s $W/s1.bin) new $(stat -c %s $W/sn.bin) ($SE)"
    for S in s64 sn; do
      M=""
      for TH in 1 8 16; do
        case $TH in 1) CC=$C1;; 8) CC=$C8;; 16) CC=$C16;; esac
        run $CC $TH $R d $W/$S.bin $W/ref.raw $TH
        run $CC $TH $T d $W/$S.bin $W/new.raw $TH
        cmp -s $W/ref.raw $W/new.raw && M="$M $TH:ok" || { M="$M $TH:DIFF"; NF=$((NF + 1)); }
      done
      L="$L | $S$M"
    done
    echo "$L"
  done
done
rm -rf $W
echo "SPLITID failures: $NF"
