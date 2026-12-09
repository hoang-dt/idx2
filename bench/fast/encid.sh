#!/bin/bash
# encid.sh <tool> <VAR> <ks> <fields> [threads]: streams with VAR=0 vs default identical? + enc speed of each
B=/home/scratch.duongh_ent/idx2bench
T=$1; VAR=$2; KS=${3:-"8 16"}; FL=${4:-"hurricane miranda nyx scale"}; TH=${5:-1}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/encid; mkdir -p $W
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
    env $VAR=0 OMP_WAIT_POLICY=passive IDX2V7_PROF=1 taskset -c $CPUS $T c $X $E $W/s0.bin $TH 3 > $W/j0.txt 2> $W/p0.txt
    OMP_WAIT_POLICY=passive IDX2V7_PROF=1 taskset -c $CPUS $T c $X $E $W/s1.bin $TH 3 > $W/j1.txt 2> $W/p1.txt
    cmp -s $W/s0.bin $W/s1.bin && SE=same || SE=DIFF
    P0=$(python3 -I -c "import json; j=json.load(open('$W/j0.txt')); print(j['bytes'], j['psnr'], j['enc_mbs'], j['dec_mbs'])")
    P1=$(python3 -I -c "import json; j=json.load(open('$W/j1.txt')); print(j['bytes'], j['psnr'], j['enc_mbs'], j['dec_mbs'])")
    R0=$(grep "v7 enc ms" $W/p0.txt | tail -1 | grep -o "rans [0-9.]*"); R1=$(grep "v7 enc ms" $W/p1.txt | tail -1 | grep -o "rans [0-9.]*")
    echo "$F k$K ${TH}t $SE | $VAR=0: $P0 $R0 | new: $P1 $R1"
  done
done
