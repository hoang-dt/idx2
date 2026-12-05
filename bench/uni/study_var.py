"""Context-merging / quantization variants of the study (bench/uni/study.sh outputs): study_var.py <dir>"""
import glob, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.txt'))):
    d = {}
    u = None
    for line in open(f):
        t = line.split()
        if t and t[0].startswith('V'):
            d[t[0]] = {t[i]: float(t[i+1]) for i in range(1, len(t)-1, 2)}
        if t and t[0] == 'units':
            u = {t[i]: float(t[i+1]) for i in range(0, len(t)-1, 2)}
    if 'VA' not in d or u is None: continue
    raw = u['signs'] + u['ref'] - u['refj']
    A = d['VA']; tot = A['ent'] + raw
    s = '%-24s q12 %+.2f%% q15 %+.2f%% |' % (os.path.basename(f)[:-4], 100*(A['q12']-A['ent'])/tot, 100*(A['q15']-A['ent'])/tot)
    for k in ['VAR3', 'VAH3', 'VAR3H3', 'VAP3']:
        s += ' %s %+.2f%%' % (k[1:], 100*(d[k]['ent']-A['ent'])/tot)
    s += ' | ctx %d dense %d seen %d | R3H3 ctx %d dense %d' % (A['ctx'], A['dense'], A['seen'], d['VAR3H3']['ctx'], d['VAR3H3']['dense'])
    print(s)
