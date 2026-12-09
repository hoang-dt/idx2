#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for V in 0 1 0 1; do
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T ${F:-hurricane} ${K:-12} ${TH:-16} IDX2V7_COLS=$V > /tmp/idx2bench/encst2.txt 2>&1
  echo "COLS=$V $(grep 'v7 enc ms' /tmp/idx2bench/encst2.txt | tail -1)"; tail -1 /tmp/idx2bench/encst2.txt | sed 's/.*"enc_s"/"enc_s"/'
done
