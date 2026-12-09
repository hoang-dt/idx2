#!/bin/bash
# psnrab.sh <tool> <threads> "ENV=a" "ENV=b" <cases field:k ...>: bytes / psnr / maxerr per env setting
B=/home/scratch.duongh_ent/idx2bench/fast
T=$1; TH=$2; SA=$3; SB=$4; shift 4
for C in "$@"; do
  F=${C%:*}; K=${C#*:}
  for S in "$SA" "$SB"; do
    R=$(TAILN=1 bash $B/run1.sh $T $F $K $TH ${S//,/ } 2>&1 | tail -1 | python3 -I -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['bytes'], d['psnr'], d['maxerr'])")
    echo "$F k$K ${TH}t $S: $R"
  done
done
