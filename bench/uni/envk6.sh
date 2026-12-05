#!/bin/bash
# kernel times (etrace6) per env setting, interleaved twice: envk6.sh <cases> <kernel regex> VAR=a VAR=b ...
S=/home/scratch.duongh_ent/idx2bench; C=$1; K=$2; shift 2
for r in 1 2; do for V in "$@"; do
  echo "-- $V"; env $V bash $S/srcuni/bench/uni/etrace6.sh $C 2>&1 | grep -E "==|$K" | sed 's/^/   /'
done; done
