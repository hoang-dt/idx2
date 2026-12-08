#!/bin/bash
# r2.sh <tool> <threads> <cases...>: run1.sh for each field:k case (all profile lines)
T=$1; TH=$2; shift 2
for C in "$@"; do F=${C%:*}; K=${C#*:}; echo "== $F k$K ${TH}t"; TAILN=${TAILN:-30} bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $T $F $K $TH; done
