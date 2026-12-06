#!/usr/bin/env python3
"""Executed instructions per CUDA source line (file-independent key: line number + text) from an ncu source csv:
lineinst.py <csv> <out.tsv>"""
import csv, sys
from collections import defaultdict
rows = list(csv.reader(open(sys.argv[1])))
for i, r in enumerate(rows):
    if r and r[0] == "Line No":
        hdr = r; start = i + 1; break
I = hdr.index("Instructions Executed")
agg = defaultdict(float); cur = None
for r in rows[start:]:
    if len(r) < len(hdr): continue
    if r[0].strip().isdigit(): cur = r[1].strip()[:110]
    if cur is None: continue
    try: agg[cur] += float(r[I] or 0)
    except ValueError: pass
with open(sys.argv[2], 'w') as o:
    for k, v in agg.items(): o.write('%.0f\t%s\n' % (v, k))
