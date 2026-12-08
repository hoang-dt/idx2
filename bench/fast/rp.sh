#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-regpipe
for G in 1200x1200x98 500x500x100; do
  bash /home/scratch.duongh_ent/idx2bench/fast/lbsw2.sh $T 1 $G IDX2V7_REGPIPE 0 1
  bash /home/scratch.duongh_ent/idx2bench/fast/lbsw2.sh $T 1 $G IDX2V7_BJ 2 4 16
done
