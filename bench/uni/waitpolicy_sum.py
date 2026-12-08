"""Summary of bench/uni/waitpolicy_ab.sh: per mode, each variant's time / the old build's under OMP_WAIT_POLICY=passive
(best over rounds per point), a throughput score (geometric mean of sqrt(encode x decode MB/s)) and the spread of the
rounds (second-best / best time per point).   python3 -I waitpolicy_sum.py <out.jsonl>"""
import json, math, sys
from collections import defaultdict
from statistics import median

def gm(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
runs = defaultdict(list)
raw = {}
for r in rows:
    runs[(r["tag"], r["mode"], r["field"], r["k"])].append((r["enc_ms"], r["dec_ms"]))
    raw[r["field"]] = r["raw_bytes"]
for mode in sorted({k[1] for k in runs}):
    pts = sorted({(f, k) for (t, m, f, k) in runs if m == mode})
    best = {(t, f, k): [min(x[j] for x in runs[(t, mode, f, k)]) for j in (0, 1)]
            for t in ("new", "old", "oldp") for f, k in pts}
    for t in ("new", "old", "oldp"):
        e = [best[(t, f, k)][0] / best[("oldp", f, k)][0] for f, k in pts]
        d = [best[(t, f, k)][1] / best[("oldp", f, k)][1] for f, k in pts]
        score = gm([raw[f] / math.sqrt(best[(t, f, k)][0] * best[(t, f, k)][1]) / 1e3 for f, k in pts])
        spread = [v[1] / v[0] for f, k in pts for j in (0, 1)
                  for v in [sorted(x[j] for x in runs[(t, mode, f, k)])] if len(v) > 1]
        rounds = f"rounds: second / best median {median(spread):.3f}, max {max(spread):.2f}" if spread else "1 round"
        print(f"{mode:6s} {t:4s} points {len(pts):2d}  time / oldp: encode {gm(e):.3f}, decode {gm(d):.3f} (geo. means)"
              f"  score {score:6.0f} MB/s  {rounds}")
