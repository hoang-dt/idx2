import csv, sys, collections
# stallsum.py <ncu source csv>: stall samples summed by reason over the kernel
rows = list(csv.reader(open(sys.argv[1])))
for i, r in enumerate(rows):
    if r and r[0] == "Line No":
        hdr = r; start = i + 1; break
cols = [(j, c) for j, c in enumerate(hdr) if c.startswith("stall_") and "Not Issued" not in c]
tot = collections.Counter()
for r in rows[start:]:
    if len(r) < len(hdr) or not r[0].strip().isdigit():
        continue
    for j, c in cols:
        try: tot[c] += float(r[j] or 0)
        except ValueError: pass
S = sum(tot.values()) or 1
for c, v in tot.most_common(12): print("  %-28s %5.1f%%" % (c[6:], 100 * v / S))
