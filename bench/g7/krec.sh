#!/bin/bash
# g7/krec.sh (MODE=dec: decode timelines) <kernel> <bin|cur> <field:tol,...> [env VAR=V,...] [reps]: a kernel's durations (us) in the encode timelines
# (tl7.sh) of a binary (cur: the srcg7 build), [reps] runs per case
K=$1; BN=$2; CASES=$3; EV=$4; N=${5:-3}
S=/home/scratch.duongh_ent/idx2bench
[ "$BN" = cur ] || export B=$BN
[ -n "$EV" ] && export $(echo $EV | tr , ' ')
for C in $(echo $CASES | tr , ' '); do
  F=${C%%:*}; E=${C##*:}
  V=""
  for R in $(seq $N); do
    V="$V $(bash $S/g7/tl7.sh $F $E ${MODE:-enc} | awk -v k=$K '$4 == k {print $2}' | head -1)"
  done
  echo "$F $E $K:$V"
done
