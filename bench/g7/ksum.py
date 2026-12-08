import sys, collections
# ksum.py <kseq.txt>: the decoder's kernels (from the first KTopTableDec) summed by name
L = [l.split(None, 2) for l in open(sys.argv[1]) if l.strip()]
i = max([k for k, l in enumerate(L) if 'KTopTableDec' in l[2]] or [0])
T = collections.OrderedDict()
for s, d, n in L[i:]:
    T[n.strip()] = T.get(n.strip(), 0) + float(d)
st = float(L[i][0]); en = float(L[-1][0]) + float(L[-1][1])
print("decode span %.1f us" % (en - st))
for n, d in sorted(T.items(), key=lambda x: -x[1])[:12]: print("  %8.1f %s" % (d, n))
