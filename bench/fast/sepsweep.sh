#!/bin/bash
# sepsweep.sh <tool> <field> <k> <threads> v1 v2 ...: IDX2V7_SEPLANES per value: enc sep / dec lift ms
T=$1; F=$2; K=$3; TH=$4; shift 4
for X in "$@"; do
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH IDX2V7_SEPLANES=$X > /tmp/idx2bench/ss.txt 2>&1
  echo "SEPLANES=$X enc $(grep 'v7 enc ms' /tmp/idx2bench/ss.txt | tail -1 | grep -o 'sep [0-9.]*') dec $(grep 'v7 dec ms' /tmp/idx2bench/ss.txt | tail -1 | grep -o 'lift [0-9.]*')"
done
