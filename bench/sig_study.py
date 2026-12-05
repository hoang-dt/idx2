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
  out["sign:none"] = cond_entropy(S, lambda r: 0, lambda r: r[1])
  out["sign:prev"] = cond_entropy(S, lambda r: r[0], lambda r: r[1])
  out["ref:none"] = cond_entropy(R, lambda r: 0, lambda r: r[2])
  out["ref:d"] = cond_entropy(R, lambda r: r[0], lambda r: r[2])
  out["ref:d,q"] = cond_entropy(R, lambda r: (r[0], r[1]), lambda r: r[2])
  return out


def main():
  d = sys.argv[1]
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
