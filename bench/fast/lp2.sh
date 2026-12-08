#!/bin/bash
# lp2.sh <tool> <field> <k> <threads> [env...]: the new lifting's per-phase cycles (last run)
T=$1; F=$2; K=$3; TH=$4; shift 4
TAILN=200 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH "$@" > /tmp/idx2bench/lp2.txt
grep "v7 lift inv" /tmp/idx2bench/lp2.txt | tail -${NL:-4}; grep "v7 dec ms" /tmp/idx2bench/lp2.txt | tail -1
