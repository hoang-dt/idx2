#!/bin/bash
# kernel times under env settings: envk.sh <field:tol,...> <kernel names, comma-separated> VAR=a VAR=b ...  (one etrace per setting)
C=$1; K=$(echo $2 | tr , "|"); shift 2
for E in "$@"; do
  echo "## $E"
  env $E bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/etrace.sh $C | grep -E "==|$K"
done
