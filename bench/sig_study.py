#!/usr/bin/env python3
"""Entropy-coding study of the v1.1 octree coder's bits (counts from IDX2_SIG_STATS, see idx2BrickCoder.cpp).

  python3 -I sig_study.py <stats dir> [<container study dir>...]

For every stats file <field>_<k>.txt: raw bits (significance decisions, signs, refinement bits) and the cost of a
static per-file model (conditional entropy + ~12 bits per used probability) for candidate context sets; the joint
child-mask alternative; signs and refinement bits with contexts. If container study results are given, the
estimate is related to the v1.1 file size (with zstd).
"""
import glob, json, math, os, sys
from collections import defaultdict


def load(path):
  B, J, S, R = [], [], [], []
  implied = 0
  for line in open(path):
    t = line.split()
    v = list(map(int, t[1:]))
    if t[0] == "B":
      B.append(v)       # hc r ps ns na last bit n
    elif t[0] == "J":
      J.append(v)       # hc r ncand mask psb n
    elif t[0] == "S":
      S.append(v)       # prev bit n
    elif t[0] == "R":
      R.append(v)       # d q bit n
    elif t[0] == "I":
      implied = v[0]
  return B, J, S, R, implied


def cond_entropy(rows, ctx, sym):
  """sum over contexts of n * H(symbol | context) + model cost (12 bits per symbol value seen per context)"""
  tab = defaultdict(lambda: defaultdict(int))
  for r in rows:
    tab[ctx(r)][sym(r)] += r[-1]
  bits, model = 0.0, 0
  for c, d in tab.items():
    n = sum(d.values())
    for s, k in d.items():
      bits -= k * math.log2(k / n)
    model += 12 * max(0, len(d) - 1)
  return bits + model


def huffman_cost(rows, ctx, sym):
  """static Huffman per context (+ 6 bits per code length stored)"""
  import heapq
  tab = defaultdict(lambda: defaultdict(int))
  for r in rows:
    tab[ctx(r)][sym(r)] += r[-1]
  tot = 0
  for c, d in tab.items():
    if len(d) == 1:
      tot += 6
      continue
    h = [(k, i) for i, k in enumerate(d.values())]
    heapq.heapify(h)
    cost = 0
    while len(h) > 1:
      a, _ = heapq.heappop(h)
      b, i = heapq.heappop(h)
      cost += a + b
      heapq.heappush(h, (a + b, i))
    tot += cost + 6 * len(d)
  return tot


def clip(v, m):
  return v if v < m else m


def huff_lengths(counts):
  """code lengths of a Huffman code for {symbol: count}"""
  import heapq
  if len(counts) == 1:
    return {next(iter(counts)): 1}
  h = [(c, i, [s]) for i, (s, c) in enumerate(counts.items())]
  heapq.heapify(h)
  L = {s: 0 for s in counts}
  k = len(h)
  while len(h) > 1:
    a = heapq.heappop(h)
    b = heapq.heappop(h)
    for s in a[2] + b[2]:
      L[s] += 1
    heapq.heappush(h, (a[0] + b[0], k, a[2] + b[2]))
    k += 1
  return L


def model_cost(J, ctx, train, esc_frac=0.002):
  """cost (bits) of coding the joint masks of J (rows hc r ncand mask psb lv smp n) with static Huffman codes per
  context built from the rows selected by train (unseen symbols: escape + raw mask bits; unseen contexts: raw
  bits), plus the stored model (6 bits per code length)"""
  tr = defaultdict(lambda: defaultdict(int))
  for r in J:
    if train(r):
      tr[ctx(r)][r[3]] += r[-1]
  codes = {}
  model = 0
  for c, d in tr.items():
    tot = sum(d.values())
    d2 = dict(d)
    d2["esc"] = max(1, int(tot * esc_frac))
    codes[c] = huff_lengths(d2)
    model += 6 * len(d2)
  bits = 0
  for r in J:
    c, m, n, nc = ctx(r), r[3], r[-1], r[2]
    L = codes.get(c)
    if L is None:
      bits += n * nc
    elif m in L:
      bits += n * L[m]
    else:
      bits += n * (L["esc"] + nc)
  return bits + model


def study(path):
  B, J, S, R, implied = load(path)
  raw_b = sum(r[-1] for r in B)
  raw_s = sum(r[-1] for r in S)
  raw_r = sum(r[-1] for r in R)
  raw = raw_b + raw_s + raw_r
  bit = lambda r: r[6]
  b_ctx = {
    "none": lambda r: 0,
    "hc": lambda r: r[0],
    "hc,r": lambda r: (r[0], clip(r[1], 7)),
    "hc,r,ns": lambda r: (r[0], clip(r[1], 7), r[3]),
    "hc,r,ns,na": lambda r: (r[0], clip(r[1], 7), r[3], r[4]),
    "hc,r,ns,na,last": lambda r: (r[0], clip(r[1], 7), r[3], r[4], r[5]),
    "hc,r,ps": lambda r: (r[0], clip(r[1], 15), r[2]),
    "hc,r,ps,ns,na": lambda r: (r[0], clip(r[1], 15), r[2], r[3], r[4]),
    "hc,r,ps,ns,na,last": lambda r: (r[0], clip(r[1], 15), r[2], r[3], r[4], r[5]),
  }
  out = {"raw": raw, "raw_sig": raw_b, "raw_sign": raw_s, "raw_ref": raw_r, "implied": implied}
  for name, f in b_ctx.items():
    out["sig:" + name] = cond_entropy(B, f, bit)
  # joint masks (one symbol per node and plane, candidates only); implied decisions are inside the masks, so
  # compare with raw_b + implied
  jm = lambda r: r[3]
  out["joint:hc,r,ncand"] = cond_entropy(J, lambda r: (r[0], r[1], r[2]), jm)
  out["joint:hc,r,ncand,psb"] = cond_entropy(J, lambda r: (r[0], r[1], r[2], r[4]), jm)
  out["joint_huff:hc,r,ncand"] = huffman_cost(J, lambda r: (r[0], r[1], r[2]), jm)
  out["joint_huff:hc,r,ncand,psb"] = huffman_cost(J, lambda r: (r[0], r[1], r[2], r[4]), jm)
  if J and len(J[0]) >= 8: # level and sample tags (hc r ncand mask psb lv smp n)
    raw_j = sum(r[2] * r[-1] for r in J)
    out["raw_joint"] = raw_j
    cfile = lambda r: (r[0], r[1], r[2], r[4])
    clev = lambda r: (r[0], r[1], r[2], r[4], r[5])
    out["m:file,full"] = model_cost(J, cfile, lambda r: True)
    out["m:level,full"] = model_cost(J, clev, lambda r: True)
    out["m:file,sample"] = model_cost(J, cfile, lambda r: r[6] == 1)
    out["m:level,sample"] = model_cost(J, clev, lambda r: r[6] == 1)
  out["sign:none"] = cond_entropy(S, lambda r: 0, lambda r: r[1])
  out["sign:prev"] = cond_entropy(S, lambda r: r[0], lambda r: r[1])
  out["ref:none"] = cond_entropy(R, lambda r: 0, lambda r: r[2])
  out["ref:d"] = cond_entropy(R, lambda r: r[0], lambda r: r[2])
  out["ref:d,q"] = cond_entropy(R, lambda r: (r[0], r[1]), lambda r: r[2])
  return out


def universal_study(d):
  """a fixed model (no stored table): Huffman codes per context from the joint-mask counts of the *other* fields
  (each file weighted equally), applied to each file; unseen symbols escape"""
  files = sorted(glob.glob(f"{d}/*_*.txt"))
  data = {}
  for p in files:
    name, k = os.path.basename(p)[:-4].rsplit("_", 1)
    J = load(p)[1]
    if not J or len(J[0]) < 8:
      return
    data[(name, int(k))] = J
  ctx = lambda r: (r[0], r[1], r[2], r[4])
  norm = {}
  for key, J in data.items():
    tot = sum(r[-1] for r in J)
    t = defaultdict(lambda: defaultdict(float))
    for r in J:
      t[ctx(r)][r[3]] += r[-1] / tot
    norm[key] = t
  print("field k | fixed model trained on the other fields, % of raw joint bits (no table stored) | per-file full")
  for key, J in sorted(data.items()):
    tr = defaultdict(lambda: defaultdict(float))
    for k2, t in norm.items():
      if k2[0] == key[0]:
        continue
      for c, dd in t.items():
        for s, v in dd.items():
          tr[c][s] += v
    codes = {}
    for c, dd in tr.items():
      tot = sum(dd.values())
      d2 = {s: max(v, 1e-12) for s, v in dd.items()}
      d2["esc"] = tot * 0.001
      codes[c] = huff_lengths(d2)
    bits = 0
    for r in J:
      c, m, n, nc = ctx(r), r[3], r[-1], r[2]
      L = codes.get(c)
      bits += n * nc if L is None else n * (L[m] if m in L else L["esc"] + nc)
    raw = sum(r[2] * r[-1] for r in J)
    full = model_cost(J, ctx, lambda r: True)
    print(f"{key[0]:18s} {key[1]:2d} | {100 * bits / raw:6.1f} | {100 * full / raw:6.1f}")


def main():
  d = sys.argv[1]
  if len(sys.argv) > 2 and sys.argv[2] == "--universal":
    universal_study(d)
    return
  cs_dirs = sys.argv[2:]
  sizes = {}
  for c in cs_dirs:
    for f in glob.glob(f"{c}/*/sizes.json") + glob.glob(f"{c}/sizes.json"):
      for k, rec in json.load(open(f)).items():
        sizes[(rec["field"].replace("/", "_"), rec["k"])] = rec
  rows = []
  for p in sorted(glob.glob(f"{d}/*_*.txt")):
    base = os.path.basename(p)[:-4]
    name, k = base.rsplit("_", 1)
    o = study(p)
    o["name"], o["k"] = name, int(k)
    rows.append(o)
  rows.sort(key=lambda o: (o["name"], o["k"]))
  json.dump(rows, open(f"{d}/sig_study.json", "w"), indent=1)
  print("field k | raw MB sig% sign% ref% | sig ctx (bits as % of raw sig): hc  hc,r  hc,r,ns,na  hc,r,ps,ns,na(,last) "
        "joint(psb) jhuff | sign%raw ref:d,q%raw | total best % of raw | v1.1 zstd % of raw")
  if rows and "raw_joint" in rows[0]:
    print("field k | joint masks: raw bits (incl. implied) MB | static Huffman model, % of raw: file/full level/full "
          "file/sample(1/8) level/sample")
    for o in rows:
      rj = o["raw_joint"]
      pc = lambda v: f"{100 * v / rj:6.1f}"
      print(f"{o['name']:18s} {o['k']:2d} | {rj / 8e6:8.3f} | {pc(o['m:file,full'])} {pc(o['m:level,full'])} "
            f"{pc(o['m:file,sample'])} {pc(o['m:level,sample'])}")
  for o in rows:
    rs = o["raw_sig"]
    pc = lambda v, base: f"{100 * v / base:5.1f}"
    best_sig = min(o["sig:hc,r,ps,ns,na,last"], o["sig:hc,r,ns,na,last"])
    tot = best_sig + min(o["sign:none"], o["sign:prev"]) + min(o["ref:d,q"], o["ref:none"])
    rec = sizes.get((o["name"], o["k"]))
    zs = ""
    if rec:
      st = rec["stats_z"]
      # v1.1 bytes spent on the plane chunks after zstd, minus the per-chunk metadata estimate is not separable;
      # report the whole plane-chunk bytes (with zstd) relative to the raw payload bits
      zs = f"{100 * 8 * st['plane_chunks'] / o['raw']:6.1f}"
    print(f"{o['name']:18s} {o['k']:2d} | {o['raw'] / 8e6:7.3f} {pc(rs, o['raw'])} {pc(o['raw_sign'], o['raw'])} "
          f"{pc(o['raw_ref'], o['raw'])} | {pc(o['sig:hc'], rs)} {pc(o['sig:hc,r'], rs)} {pc(o['sig:hc,r,ns,na'], rs)} "
          f"{pc(o['sig:hc,r,ps,ns,na'], rs)} {pc(o['sig:hc,r,ps,ns,na,last'], rs)} "
          f"{pc(o['joint:hc,r,ncand,psb'], rs + o['implied'])} {pc(o['joint_huff:hc,r,ncand,psb'], rs + o['implied'])} | "
          f"{pc(o['sign:prev'], o['raw_sign'])} {pc(o['ref:d,q'], o['raw_ref'])} | {pc(tot, o['raw'])} | {zs}")


if __name__ == "__main__":
  main()
