"""Summary of vs.sh: per idx2 build, thread count and point, its MB/s / SZx's MB/s at the same PSNR (SZx interpolated
log-linearly in PSNR, no extrapolation beyond 0.5 dB, as make_figures.py), best time over rounds and reps.
  python3 -I vssum.py <out.jsonl> [--points]"""
import json, math, sys
from collections import defaultdict
from statistics import median

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
best = {}
for r in rows:
    if r.get("error"):
        print("ERROR", r["run"], r["field"], r.get("k", r.get("value")), r["error"])
        continue
    f = r["field"].split("-")[0]
    key = (r["run"], f, r["threads"], r.get("k", r.get("value")))
    b = best.setdefault(key, dict(r, field=f))
    b["enc_ms"] = min(b["enc_ms"], r["enc_ms"])
    b["dec_ms"] = min(b["dec_ms"], r["dec_ms"])


def mbs(r, k):
    return r["raw_bytes"] / 1e6 / (r[k] / 1e3)


def at(pts, p, k):
    s = sorted(pts, key=lambda r: r["psnr"])
    if not s or p < s[0]["psnr"] - 0.5 or p > s[-1]["psnr"] + 0.5:
        return None
    if p <= s[0]["psnr"]:
        return mbs(s[0], k)
    if p >= s[-1]["psnr"]:
        return mbs(s[-1], k)
    for a, b in zip(s, s[1:]):
        if a["psnr"] <= p <= b["psnr"]:
            t = (p - a["psnr"]) / (b["psnr"] - a["psnr"]) if b["psnr"] > a["psnr"] else 0
            return math.exp(math.log(mbs(a, k)) * (1 - t) + math.log(mbs(b, k)) * t)


szx = defaultdict(list)
for (run, f, t, v), r in best.items():
    if run == "szx":
        szx[(f, t)].append(r)
runs = sorted({k[0] for k in best if k[0] != "szx"})
show = "--points" in sys.argv
for run in runs:
    print(f"== {run}: idx2 MB/s / SZx MB/s at idx2's PSNR (>1: idx2 faster)")
    cols = defaultdict(list)
    for (r0, f, t, k), r in sorted(best.items(), key=lambda x: (x[0][2], x[0][1], x[0][3])):
        if r0 != run:
            continue
        line = f"  {t:2d}t {f:9s} k{k:<3} {r['psnr']:6.1f} dB {r['bytes'] * 8 / (r['raw_bytes'] / (8 if r['f64'] else 4)):6.3f} bpv"
        line += f" enc {mbs(r, 'enc_ms'):7.0f} dec {mbs(r, 'dec_ms'):7.0f} MB/s"
        for kind in ("enc_ms", "dec_ms"):
            s = at(szx.get((f, t), []), r["psnr"], kind)
            if s is None:
                line += "   (no SZx point)"
                continue
            q = mbs(r, kind) / s
            cols[(t, kind)].append(q)
            line += f" | {kind[:3]} SZx {s:7.0f} x{q:5.2f}"
        if show:
            print(line)
    for t in (1, 16):
        out = []
        for kind in ("enc_ms", "dec_ms"):
            v = cols.get((t, kind))
            if v:
                out.append(f"{kind[:3]} median {median(v):5.2f} min {min(v):5.2f} wins {sum(x > 1 for x in v)}/{len(v)}")
        if out:
            print(f"  {t:2d} threads: " + "  |  ".join(out))
