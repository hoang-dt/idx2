#!/bin/bash
# prof2.sh <tool> <cases field:k:threads ...>: all profile lines (last run) per case
T=$1; shift
for C in "$@"; do
  IFS=: read F K TH <<< "$C"
  TAILN=${TAILN:-14} bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH > /tmp/idx2bench/prof2.txt 2>&1
  echo "== $F k$K ${TH}t"
  cut -c1-${CUTN:-600} /tmp/idx2bench/prof2.txt
done
