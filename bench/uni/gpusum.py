"""progressive-off GPU summary of an in-memory benchmark jsonl (gpubench.sh): per (field, k) bytes and the best encode /
decode times of master (gpu6) and the branch (gpu7), ratios (speed: master time / branch time). gpusum.py <jsonl>"""
import json, sys
from collections import defaultdict
best = defaultdict(lambda: [1e30, 1e30, 0])
for l in open(sys.argv[1]):
    try:
        j = json.loads(l)
    except ValueError:
        continue
    if j.get('mode') not in ('gpu6', 'gpu7'):
        continue
    k = (j['field'], j['k'], j['tag'])
    b = best[k]
    b[0] = min(b[0], j['enc_ms'])
    b[1] = min(b[1], j['dec_ms'])
    b[2] = j['bytes']
keys = sorted({(f, k) for f, k, t in best})
emin = dmin = 9
for f, k in keys:
    m, u = best.get((f, k, 'master')), best.get((f, k, 'unified'))
    if not m or not u:
        continue
    e, d = m[0] / u[0], m[1] / u[1]
    emin, dmin = min(emin, e), min(dmin, d)
    print('%-12s k%-2d bytes %+6.2f%%  enc %.3f  dec %.3f%s' % (f, k, 100 * (u[2] / m[2] - 1), e, d,
                                                            '  <' if min(e, d) < 0.95 else ''))
print('min enc %.3f dec %.3f' % (emin, dmin))
