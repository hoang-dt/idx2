#!/bin/bash
# wstat.sh <tool> <threads> <cases field:k ...>: per-warp stats files /tmp/idx2bench/wstat_<field>_<k>_<th>.txt
B=/home/scratch.duongh_ent/idx2bench/fast
T=$1; TH=$2; shift 2
for C in "$@"; do
  F=${C%:*}; K=${C#*:}
  TAILN=1 bash $B/run1.sh $T $F $K $TH IDX2V7_WARPSTAT=/tmp/idx2bench/wstat_${F}_${K}_${TH}.txt > /dev/null 2>&1
  cp /tmp/idx2bench/wstat_${F}_${K}_${TH}.txt /home/scratch.duongh_ent/idx2bench/fast/wst/
  echo "$F k$K ${TH}t: $(wc -l < /tmp/idx2bench/wstat_${F}_${K}_${TH}.txt) warps"
done
