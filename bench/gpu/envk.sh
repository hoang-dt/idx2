#!/bin/bash
# kernel times under env settings: envk.sh <field:tol,...> <kernel regex> VAR=a VAR=b ...  (one etrace per setting)
C=$1; K=$2; shift 2
for E in "$@"; do
  echo "## $E"
  env $E bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/etrace.sh $C | grep -E "==|$K"
done
