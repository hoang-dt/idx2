#!/bin/bash
# trenv.sh <field> <tol> [VAR=v,VAR2=w] : gpu_trace.sh with env vars; prints per-kernel sums
[ -n "$3" ] && [ "$3" != "-" ] && for kv in $(echo $3 | tr , " "); do export "$kv"; done
bash /home/scratch.duongh_ent/idx2bench/gpu_trace.sh $1 $2 > /tmp/idx2bench/trenv.txt 2>&1
python3 - <<'PY'
import re,collections
agg=collections.OrderedDict(); n=collections.Counter()
for l in open('/tmp/idx2bench/trenv.txt'):
  m=re.match(r'\s*([\d.]+) us\s+dur\s+([\d.]+)\s+gap\s+(-?[\d.]+)\s+(.*)',l)
  if m:
    k=m.group(4).strip()[:40]; agg[k]=agg.get(k,0)+float(m.group(2)); n[k]+=1
  elif 'idx2-gpu' in l: print(l.strip()[:230])
for k,v in sorted(agg.items(),key=lambda x:-x[1])[:12]: print('%8.1f %3d %s'%(v,n[k],k))
PY
