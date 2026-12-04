#!/usr/bin/env python3
"""Idealized RD model: whole-volume separable DWT (CDF 5/3 or 9/7, symmetric extension),
deadzone scalar quantization with an MSE-normalized step per subband, and zeroth-order
entropy per subband as the bit cost. Tells how much of idx2's RD gap to tthresh is
transform (5/3 vs 9/7, #levels) vs. coding.

Usage: python3 -I rd_model.py <raw file> <X> <Y> <Z> <float32|float64> [levels]
"""
import sys, math
import numpy as np

A97 = (-1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971)
K97 = 1.230174104914001


def lift_fwd(x, axis, kind):
  x = np.moveaxis(x, axis, 0)
  n = x.shape[0]
  s = x[0::2].copy(); d = x[1::2].copy()
  def nxt(s_):  # s[n+1] with symmetric extension
    r = np.empty_like(d)
    m = min(len(s_) - 1, len(d))
    r[:m] = s_[1:m + 1]
    if len(d) > m: r[m:] = s_[-1:]  # even length: x[N] mirrors x[N-2]
    return r
  def prv2(d_):
    r = np.empty_like(s)
    r[0] = d_[0]
    k = len(s) - 1
    r[1:] = d_[:k] if len(d_) >= k else np.concatenate([d_, d_[-1:]])[:k]
    return r
  def nd(d_):  # d[n] for each s index (s may be longer by 1 for odd n)
    if len(d_) == len(s): return d_
    return np.concatenate([d_, d_[-1:]])
  if kind == "53":
    d -= 0.5 * (s[:len(d)] + nxt(s))
    s += 0.25 * (prv2(d) + nd(d))
  else:
    a, b, c, e = A97
    d += a * (s[:len(d)] + nxt(s))
    s += b * (prv2(d) + nd(d))
    d += c * (s[:len(d)] + nxt(s))
    s += e * (prv2(d) + nd(d))
    s *= K97; d /= K97
  out = np.concatenate([s, d], axis=0)
  return np.moveaxis(out, 0, axis)


def lift_inv(y, axis, kind):
  y = np.moveaxis(y, axis, 0)
  n = y.shape[0]; ns = (n + 1) // 2
  s = y[:ns].copy(); d = y[ns:].copy()
  def nxt(s_):
    r = np.empty_like(d)
    m = min(len(s_) - 1, len(d))
    r[:m] = s_[1:m + 1]
    if len(d) > m: r[m:] = s_[-1:]
    return r
  def prv2(d_):
    r = np.empty_like(s)
    r[0] = d_[0]
    k = len(s) - 1
    r[1:] = d_[:k] if len(d_) >= k else np.concatenate([d_, d_[-1:]])[:k]
    return r
  def nd(d_):
    if len(d_) == len(s): return d_
    return np.concatenate([d_, d_[-1:]])
  if kind == "53":
    s -= 0.25 * (prv2(d) + nd(d))
    d += 0.5 * (s[:len(d)] + nxt(s))
  else:
    a, b, c, e = A97
    s /= K97; d *= K97
    s -= e * (prv2(d) + nd(d))
    d -= c * (s[:len(d)] + nxt(s))
    s -= b * (prv2(d) + nd(d))
    d -= a * (s[:len(d)] + nxt(s))
  x = np.empty((n,) + y.shape[1:], dtype=y.dtype)
  x[0::2] = s; x[1::2] = d
  return np.moveaxis(x, 0, axis)


def dwt(v, levels, kind):
  v = v.copy(); shp = list(v.shape); dims = []
  for l in range(levels):
    sl = tuple(slice(0, s) for s in shp)
    sub = v[sl]
    for ax in range(3):
      if shp[ax] > 1: sub = lift_fwd(sub, ax, kind)
    v[sl] = sub; dims.append(tuple(shp))
    shp = [(s + 1) // 2 for s in shp]
  return v, dims


def idwt(v, dims, kind):
  v = v.copy()
  for shp in reversed(dims):
    sl = tuple(slice(0, s) for s in shp)
    sub = v[sl]
    for ax in reversed(range(3)):
      if shp[ax] > 1: sub = lift_inv(sub, ax, kind)
    v[sl] = sub
  return v


def subbands(dims):
  """list of (slices) for each subband, finest first + final LLL"""
  out = []
  for shp in dims:
    h = [(s + 1) // 2 for s in shp]
    for code in range(1, 8):
      sl = []
      for ax in range(3):
        hi = (code >> ax) & 1
        sl.append(slice(h[ax], shp[ax]) if hi else slice(0, h[ax]))
      out.append(tuple(sl))
  shp = [(s + 1) // 2 for s in dims[-1]]
  out.append(tuple(slice(0, s) for s in shp))
  return out


def gains(shape, levels, kind):
  """synthesis energy gain per subband via impulse responses (center of subband)"""
  dims = dwt(np.zeros(shape), levels, kind)[1]
  g = []
  for sl in subbands(dims):
    c = np.zeros(shape)
    idx = tuple((s.start + s.stop) // 2 for s in sl)
    c[idx] = 1.0
    r = idwt(c, dims, kind)
    g.append(float(np.sum(r * r)))
  return g


def entropy(q):
  _, cnt = np.unique(q, return_counts=True)
  p = cnt / q.size
  return float(-(p * np.log2(p)).sum()) * q.size


def main():
  f, X, Y, Z, dt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
  levels = int(sys.argv[6]) if len(sys.argv) > 6 else 5
  a = np.fromfile(f, dtype=dt).astype(np.float64).reshape(Z, Y, X)
  rng = a.max() - a.min(); n = a.size
  for kind in ("53", "97"):
    for lv in sorted({3, levels}):
      c, dims = dwt(a, lv, kind)
      sbs = subbands(dims)
      g = gains((128, 128, 128), lv, kind)  # subband synthesis gains are ~shape independent
      for k in range(4, 30, 3):
        delta = rng * 2.0 ** -k
        bits = 0.0; rec = np.zeros_like(c)
        for sl, gi in zip(sbs, g):
          st = delta / math.sqrt(gi)
          x = c[sl]
          q = np.trunc(x / st)
          bits += entropy(q.astype(np.int64))
          rec[sl] = np.where(q != 0, np.sign(q) * (np.abs(q) + 0.5) * st, 0.0)
        r = idwt(rec, dims, kind)
        mse = float(np.mean((r - a) ** 2))
        psnr = 20 * math.log10(rng / math.sqrt(mse)) if mse > 0 else float("inf")
        print(f"{kind} L{lv} k={k:2d} bpv={bits / n:8.4f} psnr={psnr:7.2f}", flush=True)


if __name__ == "__main__":
  main()
