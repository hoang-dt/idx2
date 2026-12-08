#!/bin/bash
# scal.sh <tool> <field> <k>: decoder unit cycles (all threads) + level times at 1 and 16 threads
for TH in 1 16; do
  echo "== $TH"
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $1 $2 $3 $TH > /tmp/idx2bench/scal.txt 2>&1
  grep "v7 dec units" /tmp/idx2bench/scal.txt | tail -1 | cut -c1-200; grep "leaf rounds: setup" /tmp/idx2bench/scal.txt | tail -1; grep "v7 dec ms" /tmp/idx2bench/scal.txt | tail -1; grep "lift inv" /tmp/idx2bench/scal.txt | tail -2
done
