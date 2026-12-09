#!/bin/bash
# g7/krecv.sh <kernel> <cases field:tol,...> <VAR> <v1,v2,...> [reps]: krec.sh per value of an env variable (+ base binary)
K=$1; C=$2; VAR=$3; VALS=$4; N=${5:-3}
S=/home/scratch.duongh_ent/idx2bench
echo "-- base (${BASE:-g7b})"
bash $S/g7/krec.sh $K $S/g7/bin/idx2GpuBench.${BASE:-g7b} $C "" $N
for V in $(echo $VALS | tr , ' '); do
  echo "-- $VAR=$V"
  bash $S/g7/krec.sh $K cur $C $VAR=$V $N
done
