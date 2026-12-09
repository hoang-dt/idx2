#!/bin/bash
# g7/kpre.sh <field> <tol> [runs]: per run, v6 and v7 alternating: KMinMax, KLift3F, KLift2D durations, the last
# KEncode5's end and the whole encode span (first kernel start -> last kernel end) of the last encode (tl6.sh / tl7.sh)
S=/home/scratch.duongh_ent/idx2bench
for R in $(seq ${3:-4}); do
  for V in 6 7; do
    bash $S/g7/tl$V.sh $1 $2 enc > /tmp/idx2bench/kp.txt
    python3 - /tmp/idx2bench/kp.txt $V <<'PY'
import sys
rows = []
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) >= 4 and not p[3].startswith('['):
        try: rows.append((float(p[0]), float(p[1]), p[3]))
        except ValueError: pass
def d(n): return sum(r[1] for r in rows if r[2] == n)
enc = [r for r in rows if r[2] == 'KEncode5']
last = max(r[0] + r[1] for r in enc)
end = max(r[0] + r[1] for r in rows)
print("v%s: KMinMax %.1f KLift3F %.1f KLift2D %.1f KEncode5 sum %.1f | last KEncode5 end %.1f, end %.1f, coding %.1f" % (sys.argv[2], d('KMinMax'), d('KLift3F'), d('KLift2D'), d('KEncode5'), last, end, end - last))
PY
  done
done
