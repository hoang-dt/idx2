#!/bin/bash
# hdrstat.sh <tool> <field> <k> <threads> [reps] [ENV=v,...]: perf stat (TLB, cache) of repeated decodes (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; TH=$4; RP=${5:-10}; S=${6:-X=0}
D=/tmp/idx2bench/data
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
E=$(python3 -I -c "print(repr(2.0**-$K))")
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
W=/tmp/idx2bench/hdec; mkdir -p $W
OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s.bin $TH 1 > /dev/null 2>&1
env ${S//,/ } OMP_WAIT_POLICY=passive perf stat -e cycles,instructions,dTLB-loads,dTLB-load-misses,ls_l1_d_tlb_miss.all,l2_cache_misses_from_dc_misses taskset -c $CPUS $T dr $W/s.bin $TH $RP 2>&1 | grep -E "dec_mbs|cycles|instr|tlb|walker|l2_"
