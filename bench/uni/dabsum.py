#!/usr/bin/env python3
"""Summarize cpudab2.sh output: python3 dabsum.py <file> [label]
Prints the B/A time ratios (B: the second tool) per point as a table (rows: fields, columns: k) for encode and
decode, and their min / median / max. Ratio < 1: B faster."""
import re
import statistics
import sys

pts = {}
for line in open(sys.argv[1]):
    m = re.match(r'(\S+)\s+k(\d+)\s+stream \S+ dec \S+ \| enc ([\d.]+) -> ([\d.]+) \(([\d.]+)\) dec ([\d.]+) -> ([\d.]+) \(([\d.]+)\)', line)
    if m:
        f, k = m.group(1), int(m.group(2))
        pts[(f, k)] = (float(m.group(5)), float(m.group(8)), float(m.group(3)), float(m.group(4)), float(m.group(6)), float(m.group(7)))
fields = sorted({f for f, _ in pts})
ks = sorted({k for _, k in pts})
label = sys.argv[2] if len(sys.argv) > 2 else ''
for name, i in (('encode', 0), ('decode', 1)):
    print('%s %s B/A' % (label, name))
    print('%-10s' % '' + ''.join('%7s' % ('2^-%d' % k) for k in ks))
    for f in fields:
        print('%-10s' % f + ''.join('%7.3f' % pts[(f, k)][i] if (f, k) in pts else '%7s' % '-' for k in ks))
    v = [p[i] for p in pts.values()]
    print('  min %.3f median %.3f max %.3f (%d points)' % (min(v), statistics.median(v), max(v), len(v)))
