# Compare per-unit dumps (IDX2V6_DUMPU): ucmp.py <enc.txt> <dec.txt>
import sys
a = [l.split() for l in open(sys.argv[1])]; b = [l.split() for l in open(sys.argv[2])]
ne = nt = nv = nh = 0
for x, y in zip(a, b):
    if x[1] != y[1] or x[2] != y[2]:
        ne += 1
        if ne <= 10: print('E/bits differ', x, y)
    elif x[3] != y[3]:
        nv += 1
        if nv <= 10: print('leaf planes differ', x, y)
    elif x[4] != y[4]:
        nt += 1
        if nt <= 20: print('tails differ', x, y)
print('units %d: E/bits differ %d, planes differ %d, tails differ %d' % (len(a), ne, nv, nt))
