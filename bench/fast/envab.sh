#!/bin/bash
# envab.sh <tool> <VAR=a> <VAR=b> <cases field:k:threads ...>: enc / dec MB/s per setting, alternated (ROUNDS, 3), best
B=/home/scratch.duongh_ent/idx2bench/fast
T=$1; SA=$2; SB=$3; shift 3
for C in "$@"; do
  IFS=: read F K TH <<< "$C"
  EA=0; DA=0; EB=0; DB=0
  for RD in $(seq ${ROUNDS:-3}); do
    for S in A B; do
      [ $S = A ] && SS=$SA || SS=$SB
      R=$(TAILN=1 bash $B/run1.sh $T $F $K $TH ${SS//,/ } 2>&1 | tail -1 | python3 -I -c "import sys,json; d=json.loads(sys.stdin.read()); print(d['enc_mbs'], d['dec_mbs'])")
      read E D <<< "$R"
      if [ $S = A ]; then EA=$(python3 -I -c "print(max($EA,$E))"); DA=$(python3 -I -c "print(max($DA,$D))"); else EB=$(python3 -I -c "print(max($EB,$E))"); DB=$(python3 -I -c "print(max($DB,$D))"); fi
    done
  done
  python3 -I -c "print('%-10s k%-3s %2st  enc %8.1f -> %8.1f x %.3f | dec %8.1f -> %8.1f x %.3f' % ('$F', '$K', '$TH', $EA, $EB, $EB/$EA, $DA, $DB, $DB/$DA))"
done
