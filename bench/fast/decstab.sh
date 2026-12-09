#!/bin/bash
# decstab.sh <tool> <field> <k> <threads> "ENV=a,ENV2=b" ...: decoder unit line + value rows + dec ms per env set
T=$1; F=$2; K=$3; TH=$4; shift 4
for S in "$@"; do
  echo "== $S"
  TAILN=80 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH ${S//,/ } > /tmp/idx2bench/dsab.txt
  grep "v7 dec units" /tmp/idx2bench/dsab.txt | tail -1 | cut -c1-90
  grep "v7 dec value rows" /tmp/idx2bench/dsab.txt | tail -1
  grep "v7 dec ms" /tmp/idx2bench/dsab.txt | tail -1
done
