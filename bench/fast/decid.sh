#!/bin/bash
# decid.sh <tool> [ks] [fields] [threads]: decode a reference stream (bin/idx2V7Tool-ref) with ref and <tool>: identical?
B=/home/scratch.duongh_ent/idx2bench
T=$1; KS=${2:-"8 16"}; FL=${3:-"hurricane miranda nyx scale"}; TH=${4:-1}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/decid; mkdir -p $W
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V7Tool-ref c $X $E $W/s.bin $TH 1 > /dev/null 2>&1
    OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V7Tool-ref d $W/s.bin $W/d0.raw $TH
    OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s.bin $W/d1.raw $TH
    cmp -s $W/d0.raw $W/d1.raw && R=same || R=DIFF
    A=$(OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V7Tool-ref dr $W/s.bin $TH 3 2>/dev/null)
    Bn=$(OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s.bin $TH 3)
    echo "$F k$K ${TH}t decode $R | ref $A | new $Bn"
  done
done
