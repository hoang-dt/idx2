#!/bin/bash
# decoder A/B: kernel times of two builds, interleaved rounds (dtrace2.sh), median per kernel:
# dab.sh <binA> <binB> <cases field:eb,...> [rounds] [kernel regex]
S=/home/scratch.duongh_ent/idx2bench; A=$1; B=$2; C=$3; R=${4:-3}; K=${5:-KBfs|span}
T=/tmp/idx2uni/dab$$; mkdir -p $T
for r in $(seq $R); do bash $S/srcuni/bench/gpu/dtrace2.sh $C $A $B >> $T/o.txt; done
python3 -I - $T/o.txt "$K" <<'PY'
import re, sys, statistics as st, collections
K = re.compile(sys.argv[2])
d = collections.defaultdict(list); case = None
for l in open(sys.argv[1]):
    m = re.match(r'== (\S+) (\S+) ([AB]): "dec_s":([0-9.]+)', l)
    if m:
        case = (m.group(1), m.group(2)); v = m.group(3); d[(case, v, 'dec_s')].append(float(m.group(4)) * 1e6); continue
    m = re.match(r'\s+(.*?)\s+([0-9.]+) us', l)
    if m and case and K.search(m.group(1)):
        d[(case, v, m.group(1).strip())].append(float(m.group(2)))
    m = re.match(r'\s+span ([0-9.]+) us', l)
    if m and case:
        d[(case, v, 'span')].append(float(m.group(1)))
for c in sorted({k[0] for k in d}):
    for n in sorted({k[2] for k in d if k[0] == c}):
        a, b = d.get((c, 'A', n)), d.get((c, 'B', n))
        if a and b:
            print('%-10s %-10s %-28s A %9.1f  B %9.1f  B/A %.3f   (A %s | B %s)' % (c[0], c[1][:8], n, st.median(a), st.median(b), st.median(b) / st.median(a), ' '.join('%.0f' % x for x in a), ' '.join('%.0f' % x for x in b)))
PY
rm -rf $T
