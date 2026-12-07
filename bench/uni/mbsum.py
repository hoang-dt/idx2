"""A/B summary of an in-memory benchmark jsonl with tags A and B (tmp mb.sh / membench-style runs): per (mode, threads,
field, k) bytes A vs B and the best encode / decode times; ratios B / A (< 1: B faster). mbsum.py <jsonl> [mode]"""
import json
import statistics
import sys
from collections import defaultdict

best = defaultdict(lambda: [1e30, 1e30, 0])
for l in open(sys.argv[1]):
    try:
        j = json.loads(l)
    except ValueError:
        continue
    if 'enc_ms' not in j:
        continue
    k = (j['mode'], j.get('threads', 0), j['field'], j['k'], j['tag'])
    b = best[k]
    b[0] = min(b[0], j['enc_ms'])
    b[1] = min(b[1], j['dec_ms'])
    b[2] = j['bytes']
groups = defaultdict(list)
for (mo, th, f, k, t) in sorted(best):
    if t != 'A' or (len(sys.argv) > 2 and mo != sys.argv[2]):
        continue
    a, b = best[(mo, th, f, k, 'A')], best.get((mo, th, f, k, 'B'))
    if not b:
        continue
    e, d = b[0] / a[0], b[1] / a[1]
    groups[(mo, th)].append((e, d))
    print('%-6s t%-2s %-10s k%-2d bytes %s  enc %.3f  dec %.3f' % (mo, th, f, k, 'same' if a[2] == b[2] else 'DIFF %d %d' % (a[2], b[2]), e, d))
for (mo, th), v in sorted(groups.items()):
    es, ds = [x[0] for x in v], [x[1] for x in v]
    print('%-6s t%-2s B/A enc min %.3f median %.3f max %.3f | dec min %.3f median %.3f max %.3f (%d points)' %
          (mo, th, min(es), statistics.median(es), max(es), min(ds), statistics.median(ds), max(ds), len(v)))
