"""Throughput at matched quality: for each field and thread count, interpolate every codec's encode and
decode MB/s (log-linear in PSNR) at the PSNRs idx2 v1.1 was timed at, then compare with idx2.
Points outside a codec's timed PSNR range are not extrapolated (reported as '-')."""
import csv, math, sys, collections

rows = list(csv.DictReader(open(sys.argv[1])))
by = collections.defaultdict(list)
for r in rows:
  by[(r["field"], int(r["threads"]), r["codec"])].append(r)


def at(pts, p, key):
  pts = sorted(pts, key=lambda r: float(r["psnr_db"]))
  xs = [float(r["psnr_db"]) for r in pts]
  ys = [math.log(float(r[key])) for r in pts]
  if not xs or p < xs[0] - 0.5 or p > xs[-1] + 0.5:
    return None
  if p <= xs[0]:
    return math.exp(ys[0])
  if p >= xs[-1]:
    return math.exp(ys[-1])
  for i in range(len(xs) - 1):
    if xs[i] <= p <= xs[i + 1]:
      t = (p - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0
      return math.exp(ys[i] + t * (ys[i + 1] - ys[i]))


codecs = ["SZx", "SZ3", "SPERR", "MGARD", "tthresh"]
fields = sorted({k[0] for k in by})
wins = collections.Counter()
total = collections.Counter()
for thr in (1, 16):
  print(f"=== {thr} thread(s): MB/s at idx2's PSNR points (idx2 / other), enc | dec")
  for f in fields:
    ref = sorted(by.get((f, thr, "idx2 v1.1"), []), key=lambda r: float(r["psnr_db"]))
    if not ref:
      continue
    for r in ref:
      p = float(r["psnr_db"])
      e0, d0 = float(r["encode_mb_s"]), float(r["decode_mb_s"])
      line = f"{f:18s} {p:6.1f} dB idx2 {e0:7.1f} {d0:7.1f} |"
      for c in codecs:
        pts = by.get((f, thr, c), [])
        e, d = at(pts, p, "encode_mb_s"), at(pts, p, "decode_mb_s")
        if e is None:
          line += f" {c} -"
          continue
        line += f" {c} {e:6.1f} {d:6.1f}"
        for k, mine, other in (("enc", e0, e), ("dec", d0, d)):
          total[(thr, c, k)] += 1
          wins[(thr, c, k)] += mine > other
      print(line)
print("=== idx2 faster at matched PSNR (points won / points compared)")
for thr in (1, 16):
  for c in codecs:
    if total[(thr, c, "enc")]:
      print(f"{thr:2d}t vs {c:8s} enc {wins[(thr, c, 'enc')]}/{total[(thr, c, 'enc')]}"
            f"  dec {wins[(thr, c, 'dec')]}/{total[(thr, c, 'dec')]}")
