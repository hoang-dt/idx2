#!/bin/bash
for F in hurricane miranda nyx scale; do
  for K in 8 16; do
  TAILN=200 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh /home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast $F $K 1 | grep "v7 plan" | tail -1 | sed "s/^/$F k$K /"
  done
done
