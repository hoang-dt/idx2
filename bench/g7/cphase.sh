#!/bin/bash
# g7/cphase.sh <field> <tol> [runs] [6|7]: the coding phase of the encode (end of the last KEncode5 -> end of the last
# kernel: KGather7 / KRansGather), per run, from tl7.sh / tl6.sh timelines
S=/home/scratch.duongh_ent/idx2bench
for R in $(seq ${3:-3}); do
  if [ "${4:-7}" = 6 ]; then bash $S/g7/tl6.sh $1 $2 enc; else bash $S/g7/tl7.sh $1 $2 enc; fi > /tmp/idx2bench/cph.txt
  python3 - /tmp/idx2bench/cph.txt <<'PY'
import sys
rows = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) >= 4 and not p[3].startswith('['):
        try: rows.append((float(p[0]), float(p[1]), p[3]))
        except ValueError: pass
enc = [r for r in rows if r[2] == 'KEncode5']
last = max(r[0] + r[1] for r in enc)
endk = [r for r in rows if r[2] in ('KGather7', 'KRansGather')]
end = max(r[0] + r[1] for r in endk)
print("coding phase %.1f us (last KEncode5 end %.1f -> %.1f)" % (end - last, last, end))
PY
done
