#!/bin/bash
# lbsweep.sh <tool> <threads> VAR v1 v2 ...: lifting bench per env value (GEOMS default 512^3)
T=$1; TH=$2; V=$3; shift 3
for X in "$@"; do
  echo -n "$V=$X "
  GEOMS="${GEOMS:-512x512x512}" bash /home/scratch.duongh_ent/idx2bench/fast/lb.sh $T $TH $V=$X | python3 -I -c "import sys,json; [print(' '.join('%s %s' % (k, j[k]) for k in ('lift','fxy_ms','fz_ms','ixy_ms','iz_ms'))) for j in map(json.loads, sys.stdin)]"
done
