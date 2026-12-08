#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for TH in 16 1; do for K in 16 12; do
  echo "== nyx k$K ${TH}t"; TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T nyx $K $TH > /tmp/idx2bench/n16.txt 2>&1
  grep "v7 dec ms" /tmp/idx2bench/n16.txt | tail -1; grep "lift inv 512" /tmp/idx2bench/n16.txt | tail -1; grep "v7 dec units" /tmp/idx2bench/n16.txt | tail -1 | cut -c1-110; tail -1 /tmp/idx2bench/n16.txt | sed 's/.*"enc_s"/"enc_s"/'
done; done
