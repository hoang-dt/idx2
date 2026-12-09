#!/bin/bash
# one/mbab.sh [rounds] [fields] [ks]: in-memory benchmark (idx2Bench), the reference (one/ref; its GPU progressive-off
# mode gpu6 runs v7 with IDX2GPU_V7=1) vs the new build (srcone), interleaved rounds (order alternating); per (mode,
# threads, field, k): bytes equal?, median of the best times, speed new / ref (> 1: the new build is faster)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=/tmp/idx2bench/mbab; mkdir -p $O; rm -f $O/r.jsonl
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive IDX2GPU_V7=1
R=$S/one/ref/idx2Bench; N=$S/srcone/build-gpucheck/Source/Applications/idx2Bench
KS=${3:-6,12,18}
uptime
for F in ${2:-h m n s}; do
  case $F in
    h) FILE="$D/hurricane-TC-[500-500-100]-Float32.raw";;
    m) FILE="$D/miranda-velocityx-[384-384-256]-Float64.raw";;
    n) FILE="$D/nyx-temperature-[512-512-512]-Float32.raw";;
    s) FILE="$D/scale-T-[1200-1200-98]-Float32.raw";;
  esac
  for I in $(seq ${1:-3}); do
    ORD="ref new"; [ $((I % 2)) = 0 ] && ORD="new ref"
    for V in $ORD; do
      if [ $V = ref ]; then B=$R; M1=cpu12,cpu7; M16=cpu12,cpu7,gpu12,gpu6; else B=$N; M1=cpu12,cpu7; M16=cpu12,cpu7,gpu12,gpu7; fi
      taskset -c 33 $B "$FILE" --ks $KS --threads 1 --reps 3 --modes $M1 --tag $V 2>&1 | grep "^@@" | cut -c4- >> $O/r.jsonl
      $B "$FILE" --ks $KS --threads 16 --reps 5 --modes $M16 --tag $V 2>&1 | grep "^@@" | cut -c4- >> $O/r.jsonl
    done
  done
done
python3 - $O/r.jsonl <<'PY'
import json, sys, statistics as st
from collections import defaultdict
rows = []
for l in open(sys.argv[1]):
    try: rows.append(json.loads(l))
    except ValueError: pass
def key(r):
    m = 'gpu7' if r['mode'] == 'gpu6' else r['mode']
    return (m, r.get('threads', 0), r['field'], r['k'])
g = defaultdict(lambda: {'ref': [], 'new': []})
for r in rows:
    if 'enc_ms' in r: g[key(r)][r['tag']].append(r)
ke = list(g.keys())
ke.sort()
re_, rd_ = defaultdict(list), defaultdict(list)
print('%-6s %3s %-12s %3s %6s | %8s %8s %6s | %8s %8s %6s' % ('mode', 'th', 'field', 'k', 'bytes', 'enc ref', 'enc new', 'speed', 'dec ref', 'dec new', 'speed'))
for k in ke:
    a, b = g[k]['ref'], g[k]['new']
    if not a or not b: print(k, 'missing'); continue
    ea, eb = st.median(r['enc_ms'] for r in a), st.median(r['enc_ms'] for r in b)
    da, db = st.median(r['dec_ms'] for r in a), st.median(r['dec_ms'] for r in b)
    same = 'same' if a[0]['bytes'] == b[0]['bytes'] else 'DIFF'
    re_[k[:2]].append(ea / eb); rd_[k[:2]].append(da / db)
    print('%-6s %3s %-12s %3s %6s | %8.2f %8.2f %6.3f | %8.2f %8.2f %6.3f' % (k[0], k[1], k[2][:12], k[3], same, ea, eb, ea / eb, da, db, da / db))
for m in sorted(re_):
    print('%-6s th %-2s geomean speed new/ref: enc %.3f dec %.3f (min %.3f / %.3f)' % (m[0], m[1], st.geometric_mean(re_[m]), st.geometric_mean(rd_[m]), min(re_[m]), min(rd_[m])))
PY
