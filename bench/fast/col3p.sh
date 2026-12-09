#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for V in 0 1; do for K in 16 8; do
  echo "== nyx k$K 16t NOCOL3D=$V"
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T nyx $K 16 IDX2V7_NOCOL3D=$V > /tmp/idx2bench/c3p.txt 2>&1
  grep "v7 dec ms" /tmp/idx2bench/c3p.txt | tail -1; grep "v7 dec units" /tmp/idx2bench/c3p.txt | tail -1 | cut -c1-110
done; done
