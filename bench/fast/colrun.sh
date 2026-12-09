#!/bin/bash
T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast
for TH in 1 16; do
  for C in scale:12 scale:16 hurricane:16 hurricane:8; do
    F=${C%:*}; K=${C#*:}
    echo "== $F k$K ${TH}t"
    bash /home/scratch.duongh_ent/idx2bench/fast/dst.sh $T $F $K $TH | grep -E "dec ms|dec_mbs" | sed 's/"rel_eb.*"psnr"/psnr/' | cut -c1-200
  done
done
