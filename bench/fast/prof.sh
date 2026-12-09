#!/bin/bash
# prof.sh <tool> <threads> [ks] [fields] : IDX2V6_PROF stage lines, best-effort single run each (warm via reps)
T=$1; TH=$2; KS=${3:-"8 12 16"}; FL=${4:-"hurricane miranda nyx scale"}
D=/tmp/idx2bench/data
read C1 C16 < <(bash /home/scratch.duongh_ent/idx2bench/srcfast/bench/pick_cores.sh)
[ $TH = 1 ] && CPUS=$C1 || CPUS=0-63
echo "cores $CPUS load $(cut -d' ' -f1-3 /proc/loadavg)"
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    echo "== $F k$K"
    OMP_WAIT_POLICY=passive IDX2V6_PROF=1 taskset -c $CPUS $T c $X $E "" $TH 3 2>&1 | grep -v "^$" | grep -v "v6 dec" | tail -4
  done
done
