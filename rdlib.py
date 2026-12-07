"""BD-rate of rate-distortion curves (rows with psnr_db and bits_per_value): log2(bits/value) against PSNR, averaged
over 40-140 dB where both curves overlap (the method of bench/analyze.py). bd(t, r) > 0: t needs more bits than r."""
import csv, math, sys, collections, statistics as st
def curve(rs):
    pts = sorted((float(r["psnr_db"]), math.log2(float(r["bits_per_value"]))) for r in rs)
    out = []
    for p in pts:
        if out and p[1] <= out[-1][1]: continue
        out.append(p)
    return out
def interp(c, x):
    if x <= c[0][0]: return c[0][1]
    if x >= c[-1][0]: return c[-1][1]
    i = 1
    while c[i][0] < x: i += 1
    (x0, y0), (x1, y1) = c[i-1], c[i]
    return y1 if x1 == x0 else y0 + (y1-y0)*(x-x0)/(x1-x0)
def bd(t, r):
    if len(t) < 2 or len(r) < 2: return None
    a = max(t[0][0], r[0][0], 40); b = min(t[-1][0], r[-1][0], 140)
    if b - a < 3: return None
    s = sum(interp(t, a+(b-a)*i/199) - interp(r, a+(b-a)*i/199) for i in range(200))
    return (2**(s/200) - 1)*100
