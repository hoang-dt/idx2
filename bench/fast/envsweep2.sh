#!/bin/bash
# envsweep2.sh <tool> <field> <k> <threads> VAR v1 v2 ...: run1.sh per value; the last "v7 dec ms" / "v7 enc ms" lines + speeds
T=$1; F=$2; K=$3; TH=$4; V=$5; shift 5
for X in "$@"; do
  echo "== $V=$X"
  TAILN=40 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH $V=$X > /tmp/idx2bench/es2.txt
  grep "v7 enc ms" /tmp/idx2bench/es2.txt | tail -1; grep "v7 dec ms" /tmp/idx2bench/es2.txt | tail -1
  tail -1 /tmp/idx2bench/es2.txt | sed 's/.*"enc_s"/"enc_s"/'
done
