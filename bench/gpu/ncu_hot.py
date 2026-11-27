#!/usr/bin/env python3
"""Hot source lines from an ncu --page source --csv --print-source cuda,sass export (mixed view): aggregates the
SASS rows' stall samples onto the CUDA source line that precedes them."""
import csv, sys
from collections import defaultdict
rows = list(csv.reader(open(sys.argv[1])))
hdr = None
for i, r in enumerate(rows):
    if r and r[0] == "Line No":
        hdr = r
        start = i + 1
        break
ix = {n: i for i, n in enumerate(hdr) if n not in ("Source",)}
src_i = 1
sass_i = 3
S = hdr.index("Warp Stall Sampling (All Samples)")
I = hdr.index("Instructions Executed")
cols = [c for c in hdr if c.startswith("stall_") and "Not Issued" not in c]
agg = defaultdict(lambda: [0.0, 0.0, defaultdict(float), ""])
cur = None
for r in rows[start:]:
    if len(r) < len(hdr):
        continue
    if r[0].strip().isdigit():
        cur = (int(r[0]), r[src_i][:100])
    if cur is None:
        continue
    try:
        v = float(r[S] or 0)
        n = float(r[I] or 0)
    except ValueError:
        continue
    a = agg[cur]
    a[0] += v
    a[1] += n
    for c in cols:
        try:
            a[2][c] += float(r[hdr.index(c)] or 0)
        except ValueError:
            pass
tot = sum(a[0] for a in agg.values()) or 1
toti = sum(a[1] for a in agg.values()) or 1
print("total samples %.0f, instructions %.3g" % (tot, toti))
import os
key = (lambda x: -x[1][1]) if os.environ.get("BYINST") else (lambda x: -x[1][0])
for (ln, src), a in sorted(agg.items(), key=key)[:int(sys.argv[2]) if len(sys.argv) > 2 else 30]:
    top = sorted(a[2].items(), key=lambda x: -x[1])[:3]
    print("%5.1f%% inst %4.1f%% L%-5d %-90s %s" % (100 * a[0] / tot, 100 * a[1] / toti, ln, src.strip()[:90],
                                                  " ".join("%s=%.0f%%" % (k[6:], 100 * v / max(a[0], 1)) for k, v in top)))
