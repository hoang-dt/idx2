#!/usr/bin/env python3
"""BD-rate of the idx2 GPU codec against the CPU idx2 v1.1 and the cuSZ pipelines, plus throughput.
Usage: bd_gpu.py <gpu jsonl> <cusz jsonl> <rd.csv with the CPU curves>"""
import csv, json, math, sys
from collections import defaultdict


def curve(pts):
    pts = sorted((p, math.log2(b)) for b, p in pts if b > 0 and math.isfinite(p))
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


def bd(test, ref, lo=40, hi=140):
    if len(test) < 2 or len(ref) < 2:
        return None
    a, b = max(test[0][0], ref[0][0], lo), min(test[-1][0], ref[-1][0], hi)
    if b - a < 3:
        return None
    s = sum(interp(test, a + (b - a) * i / 199) - interp(ref, a + (b - a) * i / 199) for i in range(200))
    return (2 ** (s / 200) - 1) * 100


def load_jsonl(fn):
    by = defaultdict(list)
    for l in open(fn):
        r = json.loads(l)
        if "error" in r:
            continue
        by[(r["field"], r["codec"])].append(r)
    return by


g = load_jsonl(sys.argv[1])
c = load_jsonl(sys.argv[2])
cpu = defaultdict(list)
for r in csv.DictReader(open(sys.argv[3])):
    if r["codec"] == "idx2 v1.1":
        cpu[r["field"]].append((float(r["bits_per_value"]), float(r["psnr_db"])))
fields = sorted({f for f, _ in g})
print("BD-rate of idx2-gpu (negative = fewer bits than the reference at equal PSNR)")
for f in fields:
    G = curve([(r["bpv"], r["psnr"]) for r in g[(f, "idx2-gpu")]])
    row = ["%-18s" % f, "vs CPU v1.1 %+6.1f%%" % (bd(G, curve(cpu[f])) or float("nan"))]
    for k in ("lrz", "spl", "hicr", "hitp"):
        R = c.get((f, "cuSZ-" + k))
        v = bd(G, curve([(r["bpv"], r["psnr"]) for r in R])) if R else None
        row.append("%s %s" % (k, "%+6.1f%%" % v if v is not None else "   n/a"))
    print("  ".join(row))
print("\nThroughput GB/s (min-max over error bounds): enc / dec")
for f in fields:
    row = ["%-18s" % f]
    for k in ["idx2-gpu"] + ["cuSZ-" + x for x in ("lrz", "spl", "hicr", "hitp")]:
        R = (g if k == "idx2-gpu" else c).get((f, k))
        if not R:
            continue
        e = [r["enc_gbs"] for r in R]
        d = [r["dec_gbs"] for r in R]
        row.append("%s %.0f-%.0f / %.0f-%.0f" % (k.replace("cuSZ-", ""), min(e), max(e), min(d), max(d)))
    print("  ".join(row))
