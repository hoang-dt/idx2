#!/bin/bash
# sepab.sh <tool> <field> <k> <threads> "ENV=a,ENV2=b" ...: dec ms line + speed per env set
T=$1; F=$2; K=$3; TH=$4; shift 4
for S in "$@"; do
  echo "== $S"
  TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH ${S//,/ } > /tmp/idx2bench/sab.txt
  grep "v7 dec ms" /tmp/idx2bench/sab.txt | tail -1
  grep "v7 enc ms" /tmp/idx2bench/sab.txt | tail -1 | cut -c1-60
  tail -1 /tmp/idx2bench/sab.txt | sed 's/.*"enc_s"/"enc_s"/'
done
