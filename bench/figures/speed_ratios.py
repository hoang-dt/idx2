"""Throughput of an idx2 build / each other codec's at the same PSNR, as a markdown table (the rule of make_figures.py's
cpu_speed figure: the other codec's MB/s interpolated log-linearly in PSNR at idx2's timed points, no extrapolation
beyond 0.5 dB; median over the points). Above 1 = idx2 faster. Works on any speed.csv of export_csv.py, e.g. PR #2's
(branch cpu-v12-figures, codec "idx2 v1.2") to compare its ratios with the current ones.
  python3 -I speed_ratios.py <speed.csv> ["idx2 progressive on"]"""
import csv, math, statistics as st, sys
from collections import defaultdict

ORDER = ["SZx", "SZ3", "SPERR", "idx2 (original)", "MGARD", "tthresh"]
LABEL = {"idx2 (original)": "idx2 v1.0 (original)"}


def at(pts, p, k):
  s = sorted(pts, key=lambda r: float(r["psnr_db"]))
  if not s or p < float(s[0]["psnr_db"]) - 0.5 or p > float(s[-1]["psnr_db"]) + 0.5:
    return None
  if p <= float(s[0]["psnr_db"]):
    return float(s[0][k])
  if p >= float(s[-1]["psnr_db"]):
    return float(s[-1][k])
  for a, b in zip(s, s[1:]):
    xa, xb = float(a["psnr_db"]), float(b["psnr_db"])
    if xa <= p <= xb:
      t = (p - xa) / (xb - xa) if xb > xa else 0
      return math.exp(math.log(float(a[k])) + t * (math.log(float(b[k])) - math.log(float(a[k]))))


def rfmt(v):
  """2 significant digits below 10 (trailing zero kept), whole numbers above"""
  return f"{v:.2f}" if v < 1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"


sys.stdout.reconfigure(encoding="utf-8")
rows = list(csv.DictReader(open(sys.argv[1])))
me = sys.argv[2] if len(sys.argv) > 2 else "idx2 progressive on"
by = defaultdict(list)
for r in rows:
  by[(r["field"], int(r["threads"]), r["codec"])].append(r)
others = [c for c in ORDER if any(k[2] == c for k in by)]
cols = [(t, k) for t in (1, 16) for k in ("encode_mb_s", "decode_mb_s")]
ratio = defaultdict(list)
for (f, t, c), mine in by.items():
  if c != me:
    continue
  for oc in others:
    for r in mine:
      for k in ("encode_mb_s", "decode_mb_s"):
        v = at(by.get((f, t, oc), []), float(r["psnr_db"]), k)
        if v is not None:
          ratio[(oc, t, k)].append(float(r[k]) / v)
print(f"{me} vs | Compress, 1 thread | Decompress, 1 thread | Compress, 16 threads | Decompress, 16 threads")
print("|".join(["---"] * 5))
for oc in others:
  cells = []
  for t, k in cols:
    v = ratio.get((oc, t, k))
    cells.append("—" if not v else (f"**{rfmt(st.median(v))}×**" if st.median(v) < 1 else f"{rfmt(st.median(v))}×"))
  print(" | ".join([LABEL.get(oc, oc)] + cells))
