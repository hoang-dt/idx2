#!/bin/bash
# liftprof.sh <tool> <field> <k> <threads> [env...]: per-axis inverse lifting cycles (IDX2_LIFTPROF=1), last run
T=$1; F=$2; K=$3; TH=$4; shift 4
TAILN=80 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH IDX2_LIFTPROF=1 "$@" > /tmp/idx2bench/lp.txt
grep "lift inv" /tmp/idx2bench/lp.txt | tail -${NL:-4}; grep "v7 dec ms" /tmp/idx2bench/lp.txt | tail -1
