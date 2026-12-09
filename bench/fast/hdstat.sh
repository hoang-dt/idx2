#!/bin/bash
# hdstat.sh <tool> <field> <k> [events]: perf stat of repeated decodes (dr mode) at 1 and 16 threads (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; F=$2; K=$3; EV=${4:-cycles,instructions,task-clock}
D=/tmp/idx2bench/data
case $F in
  nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
  hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
  scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
  miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
esac
E=$(python3 -I -c "print(repr(2.0**-$K))")
W=/tmp/idx2bench/hdstat; mkdir -p $W
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
OMP_WAIT_POLICY=passive taskset -c $C1 $T c $X $E $W/s.bin 1 1 > /dev/null 2>&1
for TH in 1 16; do
  [ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
  echo "== $TH threads"
  OMP_WAIT_POLICY=passive perf stat -e $EV taskset -c $CPUS $T dr $W/s.bin $TH ${REPS:-10} 2>&1 | grep -E "dec_mbs|cycles|instructions|task-clock|elapsed|GHz" | sed 's/  */ /g'
done
