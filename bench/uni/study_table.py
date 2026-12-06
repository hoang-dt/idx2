"""Table of the significance-coding study (bench/uni/study.sh outputs): study_table.py <dir>"""
import sys, os, re, glob
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.txt'))):
    d = {}
    for line in open(f):
        t = line.split()
        if not t: continue
        k = t[0]
        d[k] = {t[i]: float(t[i + 1]) for i in range(1, len(t) - 1, 2)} if k not in ('units', 'v12bytes') else {t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2)}
    name = os.path.basename(f)[:-4]
    u = d['units']; A = d['A']; A0 = d['A0']; Bm = d['Bm']; Bd = d['Bd']; Bd2 = d['Bd2']
    raw = u['signs'] + u['ref']
    totA = A['ent'] + raw - u['refj']; totA0 = A0['ent'] + raw; totB = Bm['ent'] + Bd['ent'] + raw
    totAh = A['huf'] + raw - u['refj']
    v12 = d['v12bytes']['v12bytes'] if 'v12bytes' in d else 0
    rows.append((name, v12 * 8 / 1e6, totAh / 1e6, totA / 1e6, totA0 / 1e6, totB / 1e6, 100 * (totB / totA - 1),
                 100 * (totAh / totA - 1), A['rounds'] / max(1, Bd['rounds']), A['steps'] / max(1, Bd['steps']),
                 100 * (Bm['ent'] + Bd2['ent'] - Bm['ent'] - Bd['ent']) / totB, u['warps']))
print('%-24s %8s %8s %8s %8s %8s %7s %7s %6s %6s %6s %6s' % ('field_k', 'v12Mb', 'A-huf', 'A', 'A0', 'B', 'B/A%', 'huf%', 'rndA/B', 'stpA/B', 'Bd2%', 'warps'))
for r in rows:
    print('%-24s %8.3f %8.3f %8.3f %8.3f %8.3f %+7.2f %+7.2f %6.2f %6.2f %+6.2f %6d' % r)
