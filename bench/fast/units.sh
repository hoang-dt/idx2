#!/bin/bash
# units.sh <tool> <field> <k> <th> "ENV=a" ...: the decoder's unit Mcycles line per env setting
T=$1; F=$2; K=$3; TH=$4; shift 4
for S in "$@"; do
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH ${S//,/ } > /tmp/idx2bench/units.txt
  echo "$S: $(grep 'v7 dec units' /tmp/idx2bench/units.txt | tail -1 | cut -c30-200)"
done
