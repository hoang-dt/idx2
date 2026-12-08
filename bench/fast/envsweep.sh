#!/bin/bash
# envsweep.sh <tool> <field> <k> <threads> VAR v1 v2 ...: run1.sh per value, the units/rows/dec lines
T=$1; F=$2; K=$3; TH=$4; V=$5; shift 5
for X in "$@"; do
  echo "== $V=$X"
  bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH $V=$X | tail -4 | grep -E "units Mcycles|leaf rounds|dec_mbs" | sed 's/"rel_eb.*"threads"/ /'
done
