#!/bin/bash
# dst2.sh <tool> <cases field:k:threads ...>: decoder + encoder stage lines
T=$1; shift
for C in "$@"; do
  IFS=: read F K TH <<< "$C"
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH > /tmp/idx2bench/dst2.txt 2>&1
  echo "== $F k$K ${TH}t"
  grep "v7 enc ms" /tmp/idx2bench/dst2.txt | tail -1; grep "v7 dec ms" /tmp/idx2bench/dst2.txt | tail -1; tail -1 /tmp/idx2bench/dst2.txt | sed 's/.*"enc_s"/"enc_s"/'
done
