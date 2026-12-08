#!/bin/bash
# hugeab.sh <tool> <cases field:k:threads ...>: enc / dec MB/s with IDX2V7_HUGE=0,1,2,3 (2 rounds)
T=$1; shift
B=/home/scratch.duongh_ent/idx2bench/fast
for C in "$@"; do
  IFS=: read F K TH <<< "$C"
  for RD in 1 2; do
    for H in 0 3; do
      export IDX2V7_HUGE=$H
      R=$(TAILN=1 bash $B/run1.sh $T $F $K $TH 2>&1 | tail -1 | python3 -I -c "import sys,json; d=json.loads(sys.stdin.read()); print('enc %7.1f dec %7.1f' % (d['enc_mbs'], d['dec_mbs']))")
      echo "$F k$K ${TH}t huge=$H: $R"
    done
  done
done
