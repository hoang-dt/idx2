#!/usr/bin/env python3
# sassx.py <ncu src.csv> [top]: executed warp instructions per SASS opcode and the hottest SASS addresses (ncu --page source
# --print-source cuda,sass); also the total
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1], newline="")))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
hdr = None
ops = collections.Counter()
by_addr = []
tot = 0
for r in rows:
    if len(r) > 8 and r[0] == "Line No" or (len(r) > 8 and r[0] == "Address"):
        hdr = r
        continue
    if hdr is None or len(r) < len(hdr):
        continue
    d = dict(zip(hdr, r))
    if "Address" not in d or not d.get("Address", "").startswith("0x") and not d.get("Address", "").isdigit():
        continue
    src = d.get("Source", "")
    try:
        n = int(float(d.get("Instructions Executed", "0") or 0))
    except ValueError:
        continue
    if not n:
        continue
    op = src.strip().split()
    if not op:
        continue
    o = op[0]
    if o.startswith("@"):
        o = op[1] if len(op) > 1 else o
    ops[o.split(".")[0]] += n
    tot += n
    by_addr.append((n, d["Address"], src.strip()))
print("total warp instructions %d" % tot)
for o, n in ops.most_common(top):
    print("%10d %5.1f%% %s" % (n, 100.0 * n / tot, o))
