#!/bin/bash
# lbsw2.sh <tool> <threads> <geom> VAR v1 v2 ...
T=$1; TH=$2; G=$3; V=$4; shift 4
for X in "$@"; do echo -n "$V=$X "; GEOMS=$G bash /home/scratch.duongh_ent/idx2bench/fast/lb.sh $T $TH $V=$X | python3 -I -c "import sys,json; [print(' '.join('%s %s' % (k, j[k]) for k in ('lift','fxy_ms','fz_ms','ixy_ms','iz_ms'))) for j in map(json.loads, sys.stdin)]"; done
