#!/bin/bash
# one/mbab16.sh [rounds] [fields] [ks]: mbab.sh's 16-thread CPU modes only (cpu12, cpu7), more rounds: the reference vs
# the new build, interleaved (order alternating), medians of the best times, speed new / ref
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=/tmp/idx2bench/mbab16; mkdir -p $O; rm -f $O/r.jsonl
export OMP_WAIT_POLICY=passive
R=$S/one/ref/idx2Bench; N=$S/srcone/build-gpucheck/Source/Applications/idx2Bench
uptime
for F in ${2:-h m n s}; do
  case $F in
    h) FILE="$D/hurricane-TC-[500-500-100]-Float32.raw";;
    m) FILE="$D/miranda-velocityx-[384-384-256]-Float64.raw";;
    n) FILE="$D/nyx-temperature-[512-512-512]-Float32.raw";;
    s) FILE="$D/scale-T-[1200-1200-98]-Float32.raw";;
  esac
  for I in $(seq ${1:-8}); do
    ORD="ref new"; [ $((I % 2)) = 0 ] && ORD="new ref"
    for V in $ORD; do
      B=$R; [ $V = new ] && B=$N
      $B "$FILE" --ks ${3:-6,12,18} --threads 16 --reps 5 --modes cpu12,cpu7 --tag $V 2>&1 | grep "^@@" | cut -c4- >> $O/r.jsonl
    done
  done
done
uptime
python3 - $O/r.jsonl <<'PY'
import json, sys, statistics as st
from collections import defaultdict
g = defaultdict(lambda: {'ref': [], 'new': []})
for l in open(sys.argv[1]):
    try: r = json.loads(l)
    except ValueError: continue
    if 'enc_ms' in r: g[(r['mode'], r['field'], r['k'])][r['tag']].append(r)
re_, rd_ = defaultdict(list), defaultdict(list)
for k in sorted(g):
    a, b = g[k]['ref'], g[k]['new']
    ea, eb = st.median(r['enc_ms'] for r in a), st.median(r['enc_ms'] for r in b)
    da, db = st.median(r['dec_ms'] for r in a), st.median(r['dec_ms'] for r in b)
    re_[k[0]].append(ea / eb); rd_[k[0]].append(da / db)
    print('%-6s %-12s %3s | enc %7.2f %7.2f %6.3f | dec %7.2f %7.2f %6.3f' % (k[0], k[1][:12], k[2], ea, eb, ea / eb, da, db, da / db))
for m in sorted(re_):
    print('%-6s 16 threads geomean speed new/ref: enc %.3f dec %.3f (min %.3f / %.3f)' % (m, st.geometric_mean(re_[m]), st.geometric_mean(rd_[m]), min(re_[m]), min(rd_[m])))
PY
