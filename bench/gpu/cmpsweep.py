#!/usr/bin/env python3
"""Compare two idx2 GPU sweeps (gpu_sweep.sh outputs) and cuSZ: python3 cmpsweep.py <old.jsonl> <new.jsonl> [cusz.jsonl]
Per field/tolerance: bytes and PSNR change, encode/decode GB/s old -> new, and the fastest / best-ratio cuSZ speeds."""
import json, sys, statistics as st


def load(f):
    return {(r["field"], round(r["rel_eb"], 12)): r for r in map(json.loads, open(f)) if "field" in r}


A, B = load(sys.argv[1]), load(sys.argv[2])
C = {}
if len(sys.argv) > 3:
    for r in map(json.loads, open(sys.argv[3])):
        if "field" in r:
            C.setdefault((r["field"], round(r.get("rel_eb", r.get("eb", 0)), 12)), []).append(r)
print("%-18s %6s | %9s %7s | %6s %6s %5s | %6s %6s %5s | %s" % ("field", "tol", "bytes", "dPSNR", "encA", "encB", "x", "decA", "decB", "x", "cuSZ enc/dec (lrz, hicr)"))
re, rd = [], []
for k in sorted(B, key=lambda k: (k[0], -k[1])):
    if k not in A:
        continue
    a, b = A[k], B[k]
    re.append(b["enc_gbs"] / a["enc_gbs"])
    rd.append(b["dec_gbs"] / a["dec_gbs"])
    cz = ""
    for r in C.get(k, []):
        cz += " %s %.0f/%.0f" % (r.get("codec", "?").replace("cuSZ-", "")[:4], r.get("enc_gbs", 0), r.get("dec_gbs", 0))
    print("%-18s %6.0e | %+8.3f%% %+7.3f | %6.1f %6.1f %5.2f | %6.1f %6.1f %5.2f |%s" % (
        k[0], k[1], 100.0 * (b["bytes"] / a["bytes"] - 1), b["psnr"] - a["psnr"], a["enc_gbs"], b["enc_gbs"], b["enc_gbs"] / a["enc_gbs"],
        a["dec_gbs"], b["dec_gbs"], b["dec_gbs"] / a["dec_gbs"], cz))
print("geomean encode x%.3f (min %.3f, max %.3f)  decode x%.3f (min %.3f)" % (st.geometric_mean(re), min(re), max(re), st.geometric_mean(rd), min(rd)))
