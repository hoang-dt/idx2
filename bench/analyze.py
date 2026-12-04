#!/usr/bin/env python3
"""Summarize bench.py JSONL results: per-field BD-rate of each tag vs a reference tag.

BD-rate = average % change in bits/value at equal PSNR over the overlapping PSNR range
(clipped to [--lo, --hi]); negative = fewer bits than the reference. Uses piecewise-linear
interpolation of log2(bpv) vs PSNR (robust for the sparse, monotone sweeps we have).

Usage: python3 -I analyze.py results/*.jsonl --ref idx2-base [--tags a,b] [--lo 40 --hi 140]
"""
import argparse, glob, json, math, collections
import numpy as np


def load(paths):
  rows = []
  for p in paths:
    for f in glob.glob(p):
      with open(f) as fh:
        for line in fh:
          line = line.strip()
          if line:
            r = json.loads(line)
            if "psnr" in r and math.isfinite(r["psnr"]) and r["bpv"] > 0:
              rows.append(r)
  return rows


def curve(rows):
  pts = sorted((r["psnr"], math.log2(r["bpv"])) for r in rows)
  # keep a monotone (in rate) hull: drop points that are dominated
  out = []
  for p, lr in pts:
    if out and lr <= out[-1][1]:
      continue
    out.append((p, lr))
  return np.array(out)


def bd_rate(test, ref, lo, hi):
  if len(test) < 2 or len(ref) < 2:
    return None
  a = max(test[0, 0], ref[0, 0], lo)
  b = min(test[-1, 0], ref[-1, 0], hi)
  if b - a < 3:
    return None
  g = np.linspace(a, b, 200)
  lt = np.interp(g, test[:, 0], test[:, 1])
  lr = np.interp(g, ref[:, 0], ref[:, 1])
  return (2.0 ** float(np.mean(lt - lr)) - 1) * 100, (a, b)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("files", nargs="+")
  ap.add_argument("--ref", default="idx2-base")
  ap.add_argument("--tags", default="")
  ap.add_argument("--lo", type=float, default=40)
  ap.add_argument("--hi", type=float, default=140)
  ap.add_argument("--speed", action="store_true", help="print mean enc/dec MB/s per tag and field")
  args = ap.parse_args()
  rows = load(args.files)
  by = collections.defaultdict(list)
  for r in rows:
    by[(r["tag"], r["field"])].append(r)
  tags = args.tags.split(",") if args.tags else sorted({t for t, _ in by})
  fields = sorted({f for _, f in by})
  print(f"BD-rate (% bits vs {args.ref}, PSNR in [{args.lo},{args.hi}]); negative is better")
  print(f"{'field':24}" + "".join(f"{t[:14]:>15}" for t in tags))
  acc = collections.defaultdict(list)
  for f in fields:
    if (args.ref, f) not in by:
      continue
    ref = curve(by[(args.ref, f)])
    line = f"{f:24}"
    for t in tags:
      if (t, f) not in by:
        line += f"{'-':>15}"; continue
      res = bd_rate(curve(by[(t, f)]), ref, args.lo, args.hi)
      if res is None:
        line += f"{'n/a':>15}"; continue
      acc[t].append(res[0])
      line += f"{res[0]:>+14.1f}%"
    print(line)
  print(f"{'MEAN':24}" + "".join(f"{(np.mean(acc[t]) if acc[t] else float('nan')):>+14.1f}%" for t in tags))
  if args.speed:
    print("\nmean encode / decode MB/s (raw bytes / wall s)")
    for t in tags:
      for f in fields:
        rs = by.get((t, f))
        if rs:
          print(f"{t:16} {f:24} enc {np.mean([r['enc_mbs'] for r in rs]):8.1f}  dec {np.mean([r['dec_mbs'] for r in rs]):8.1f}")


if __name__ == "__main__":
  main()
