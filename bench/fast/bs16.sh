#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for F in nyx:16 scale:16 hurricane:16; do
  for B in 4 3 4 3; do
    echo -n "${F} BS=$B "; TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T ${F%:*} ${F#*:} 16 IDX2V7_BS=$B | tail -1 | sed 's/.*"dec_s"/"dec_s"/'
  done
done
