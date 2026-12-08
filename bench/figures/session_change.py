"""How much each codec's measured throughput changed between two timing sessions: for every codec, thread count and
field, the new session's MB/s / the old session's at the same PSNR (old interpolated log-linearly in PSNR, no
extrapolation). Tells whether a change of idx2's speed ratios comes from idx2 or from the other codec.
  python3 -I session_change.py <old speed.csv> <new speed.csv>
e.g. old = PR #2's data (branch cpu-v12-figures: whole commands, SZx at 16 threads in its serial mode 3),
new = data/speed.csv of bench-comparison-figures (library calls in memory). "idx2 v1.2" is matched with
"idx2 progressive on"."""
import csv, math, sys
from collections import defaultdict
from statistics import median


def load(path):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        c = {"idx2 v1.2": "idx2 progressive on"}.get(r["codec"], r["codec"])
        d[(c, r["threads"], r["field"])].append((float(r["psnr_db"]), float(r["encode_mb_s"]), float(r["decode_mb_s"])))
    return d


def interp(pts, p, k):
    pts = sorted(pts)
    for a, b in zip(pts, pts[1:]):
        if a[0] <= p <= b[0]:
            t = 0 if b[0] == a[0] else (p - a[0]) / (b[0] - a[0])
            return math.exp(math.log(a[k]) * (1 - t) + math.log(b[k]) * t)
    return None


old, new = load(sys.argv[1]), load(sys.argv[2])
res = defaultdict(lambda: ([], []))
for (c, t, f), pts in new.items():
    if (c, t, f) not in old:
        continue
    for p, e, d in pts:
        oe, od = interp(old[(c, t, f)], p, 1), interp(old[(c, t, f)], p, 2)
        if oe:
            res[(c, t)][0].append(e / oe)
            res[(c, t)][1].append(d / od)
fmt = lambda v: f"{median(v):5.2f}x ({min(v):.2f}-{max(v):.2f})"
print(f"{'codec':22s} threads points  {'compress new/old':24s} decompress new/old")
for (c, t), (e, d) in sorted(res.items(), key=lambda x: (int(x[0][1]), x[0][0])):
    print(f"{c:22s} {t:>7s} {len(e):6d}  {fmt(e):24s} {fmt(d)}")
