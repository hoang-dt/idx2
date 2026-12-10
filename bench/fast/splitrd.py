"""Progressive-off sizes of a new build vs master (bench/fast/splitrd.sh rows; bench.py jsonl: field, value, bytes,
bpv, psnr): per field the lowest-rate point's bytes (new / master), every point's ratio, and the BD-rates (40-140 dB,
log2 bits per value vs PSNR, as the PR figures) of new vs master and of each vs progressive on.
python3 -I splitrd.py <new rd_off.jsonl> <master rd_off.jsonl> <rd_on.jsonl>"""
import json, math, statistics, sys
from collections import defaultdict


def load(p):
    d = defaultdict(dict)
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            d[r["field"]][round(r["value"], 12)] = r
    return d


def curve(rs):
    pts = sorted((r["psnr"], math.log2(r["bpv"])) for r in rs)
    out = []
    for p in pts:
        if out and p[1] <= out[-1][1]:
            continue
        out.append(p)
    return out


def interp(c, x):
    if x <= c[0][0]:
        return c[0][1]
    if x >= c[-1][0]:
        return c[-1][1]
    i = 1
    while c[i][0] < x:
        i += 1
    (x0, y0), (x1, y1) = c[i - 1], c[i]
    return y1 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def bd(t, r):
    if len(t) < 2 or len(r) < 2:
        return None
    a, b = max(t[0][0], r[0][0], 40), min(t[-1][0], r[-1][0], 140)
    if b - a < 3:
        return None
    s = sum(interp(t, a + (b - a) * i / 199) - interp(r, a + (b - a) * i / 199) for i in range(200))
    return (2 ** (s / 200) - 1) * 100


new, old, on = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
rows, allr, bnm, bno, boo = [], [], [], [], []
for f in sorted(new):
    common = sorted(set(new[f]) & set(old[f]))
    if not common:
        continue
    lo = max(common)  # the largest tolerance: the lowest rate
    for v in common:
        allr.append(new[f][v]["bytes"] / old[f][v]["bytes"])
        if abs(new[f][v]["psnr"] - old[f][v]["psnr"]) > 1e-6:
            print("PSNR differs", f, v, new[f][v]["psnr"], old[f][v]["psnr"])
    a, b = curve(new[f].values()), curve(old[f].values())
    c = curve(on[f].values()) if f in on else None
    x, y, z = bd(a, b), bd(a, c) if c else None, bd(b, c) if c else None
    bnm.append(x)
    if y is not None and z is not None:
        bno.append(y)
        boo.append(z)
    rows.append((f, old[f][lo]["bytes"], new[f][lo]["bytes"], old[f][lo]["psnr"], x, z, y))
print(f"{'field':30s} {'lowest pt':>9s} {'master B':>10s} {'new B':>10s} {'new/m':>6s} | BD new-m  off-on m  off-on new")
for f, mb, nb, ps, x, z, y in rows:
    print(f"{f:30s} {ps:7.1f}dB {mb:10d} {nb:10d} {nb / mb:6.3f} | {x:+7.2f}% {z:+8.2f}% {y:+9.2f}%")
print(f"points: {len(allr)}, new / master bytes median {statistics.median(allr):.4f}, min {min(allr):.4f}, max {max(allr):.4f}")
print(f"lowest points: new / master median {statistics.median([r[2] / r[1] for r in rows]):.3f}")
print(f"BD new vs master: median {statistics.median(bnm):+.2f}%, mean {statistics.mean(bnm):+.2f}%")
print(f"BD off vs on: master median {statistics.median(boo):+.2f}% (on smaller on {sum(v > 0 for v in boo)}/{len(boo)}), "
      f"new median {statistics.median(bno):+.2f}% (on smaller on {sum(v > 0 for v in bno)}/{len(bno)})")
