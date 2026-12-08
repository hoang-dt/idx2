#!/bin/bash
# g7/krecd.sh <kernel> <bin|cur> <field:tol,...> [reps]: a kernel's summed durations (us) over the last decode of a bench
# run (tl7.sh dec; e.g. KRecon runs once per level), per run, for a binary (cur: the srcg7 build; v6: master, v6 streams)
K=$1; BN=$2; CASES=$3; N=${4:-3}
S=/home/scratch.duongh_ent/idx2bench
[ "$BN" = cur ] || export B=$BN; V7=1; [ "$BN" = v6 ] && { export B=$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench; V7=0; }
for C in $(echo $CASES | tr , ' '); do
  F=${C%%:*}; E=${C##*:}
  V=""
  for R in $(seq $N); do
    V="$V $(bash $S/g7/tl7.sh $F $E dec $V7 | awk -v k=$K '$4 == k {s += $2} END {printf "%.1f", s}')"
  done
  echo "$F $E $K (sum):$V"
done
