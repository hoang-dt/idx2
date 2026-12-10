"""Summary of bench/fast/splitab.sh rows: per field, k and threads, each cfg's bytes and best encode / decode ms over
the rounds (each round's value: idx2Bench's best of reps), as ratios to the first cfg (time: < 1 = faster), and the
round spread of the decode (max / min). python3 -I splitab.py <jsonl> [base cfg]"""
import json, sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
g = defaultdict(list)
cfgs = []
for r in rows:
    if r.get("error"):
        print("ERROR", r)
        continue
    if r["cfg"] not in cfgs:
        cfgs.append(r["cfg"])
    g[(r["field"], r["k"], r["threads"], r["cfg"])].append(r)
base = sys.argv[2] if len(sys.argv) > 2 else cfgs[0]
others = [c for c in cfgs if c != base]
print("rounds per cell:", sorted({len(v) for v in g.values()}), "base:", base)
for th in sorted({k[2] for k in g}):
    print(f"\n=== {th} thread(s): best ms over rounds; ratios to {base}")
    ratios = defaultdict(list)
    for f in sorted({k[0] for k in g}):
        for k in sorted({key[1] for key in g if key[0] == f}):
            b = g.get((f, k, th, base))
            if not b:
                continue
            bd, be = min(r["dec_ms"] for r in b), min(r["enc_ms"] for r in b)
            line = f"{f:22s} k={k:2d} {base}: dec {bd:7.1f} enc {be:7.1f} {b[0]['bytes']:10d}B"
            for c in others:
                v = g.get((f, k, th, c))
                if not v:
                    continue
                d, e = min(r["dec_ms"] for r in v), min(r["enc_ms"] for r in v)
                sp = max(r["dec_ms"] for r in v) / d
                ratios[c].append(d / bd)
                line += (f" | {c}: dec {d:7.1f} x{d / bd:4.2f} (spread {sp:4.2f}) enc x{e / be:4.2f}"
                         f" bytes x{v[0]['bytes'] / b[0]['bytes']:5.3f}")
                if abs(v[0]["psnr"] - b[0]["psnr"]) > 1e-3:
                    line += f" PSNR {b[0]['psnr']} vs {v[0]['psnr']}"
            print(line)
    for c, rs in ratios.items():
        rs.sort()
        print(f"  {c}/{base} decode: median x{rs[len(rs) // 2]:.3f}, min x{rs[0]:.3f}, max x{rs[-1]:.3f} ({len(rs)} points)")
