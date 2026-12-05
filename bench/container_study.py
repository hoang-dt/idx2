#!/usr/bin/env python3
"""Container study (CPU v1.1 -> v1.2): where the bytes of an idx2 v1.1 file go, and what alternative
chunk layouts would cost, from the encoder's stream dump (IDX2_DUMP_STREAMS, 1 thread).

  run:      python3 -I container_study.py run --exe <idx2App> --out <dir> [--fields a,b] [--ks 6,9,..] [--core 33]
  analyze:  python3 -I container_study.py analyze --out <dir>

run: for every (field, k) encodes at tol = range * 2^-k twice (zstd chunk stage on / off), keeps the dump
(gzip), the data bytes and the statistics block of the .idx2 file (sizes.json).
analyze: rebuilds the v1.1 raw chunk sizes from the dump (validated against the zstd-off file sizes) and
prices the alternatives (bit-packed streams, implied brick lists, size codes, exponent codes).
"""
import argparse, gzip, json, math, os, re, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

FIELDS = ["miranda/velocityx", "hurricane/TC", "nyx/temperature", "scale/T"]
KS = [6, 9, 12, 15, 18, 21, 24]


def stats_block(meta_path):
  txt = open(meta_path).read()
  out = {}
  for key, pat in [("plane_chunks", r"bit plane chunk: total = (\d+)"),
                   ("brick_deltas", r"brick deltas = (\d+)"),
                   ("brick_sizes", r"brick sizes = (\d+)"),
                   ("chunk_sizes", r"\(metadata\) chunk sizes = (\d+)"),
                   ("chunk_addrs", r"chunk addresses: uncompressed = \d+, compressed = (\d+)"),
                   ("exp_raw", r"uncompressed: total = (\d+)"),
                   ("exp_comp", r"compressed: total = (\d+) avg")]:
    m = re.search(pat, txt)
    out[key] = int(m.group(1)) if m else None
  head = txt.split("---------------- Statistics")[0]
  out["meta_bytes"] = len(head.encode())
  m = re.search(r"\(bricks-per-chunk (\d+)\)", txt)
  out["bricks_per_chunk"] = int(m.group(1))
  return out


def cmd_run(a):
  fields = a.fields.split(",") if a.fields else FIELDS
  ks = [int(k) for k in a.ks.split(",")] if a.ks else KS
  os.makedirs(a.out, exist_ok=True)
  res_path = f"{a.out}/sizes.json"
  res = json.load(open(res_path)) if os.path.exists(res_path) else {}
  for key in fields:
    path, dims, dtype = bench.stage(key)
    import numpy as np
    x = np.fromfile(path, dtype=dtype)
    rng = float(x.max()) - float(x.min())
    del x
    name, field = os.path.basename(path).split("-")[:2]
    for k in ks:
      tol = rng * 2.0 ** -k
      rec = {"field": key, "k": k, "tol": tol, "nvals": dims[0] * dims[1] * dims[2]}
      for z in (1, 0):
        work = f"/tmp/idx2cpu/cs/{name}{field}{k}{z}"
        shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
        env = dict(os.environ, IDX2_CHUNK_ZSTD=str(z))
        if z == 1:
          env["IDX2_DUMP_STREAMS"] = f"{work}/streams.txt"
        cmd = ["taskset", "-c", str(a.core), a.exe, "--encode", path, "--tolerance", repr(tol),
               "--out_dir", f"{work}/enc", "--threads", "1"]
        subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
        tag = "z" if z else "raw"
        rec[f"data_{tag}"] = bench.dir_bytes(f"{work}/enc/{name}")
        rec[f"stats_{tag}"] = stats_block(f"{work}/enc/{name}/{field}.idx2")
        if z == 1:
          dump = f"{a.out}/{name}_{field}_{k}.txt.gz"
          with open(f"{work}/streams.txt", "rb") as fi, gzip.open(dump, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        shutil.rmtree(work, ignore_errors=True)
      res[f"{key}:{k}"] = rec
      json.dump(res, open(res_path, "w"), indent=1)
      print(key, k, rec["data_z"], rec["data_raw"], flush=True)


# ------------------------------------------------------------------ codes (lengths in bits)
def varbyte_bits(v):
  n = 1
  while v >= 128:
    v >>= 7; n += 1
  return 8 * n


def gamma_bits(v):  # Elias gamma of v >= 1
  return 2 * int(math.floor(math.log2(v))) + 1


def expgolomb_bits(v, k):  # exp-Golomb of order k, v >= 0
  return gamma_bits((v >> k) + 1) + k


def tb_bits(n, x):  # truncated binary code of x in [0, n)
  if n <= 1:
    return 0
  k = int(math.floor(math.log2(n)))
  u = (1 << (k + 1)) - n
  return k if x < u else k + 1


def bic_bits(vals, lo, hi):
  """binary interpolative code of a non-decreasing list of ints in [lo, hi]"""
  tot = 0
  stack = [(0, len(vals), lo, hi)]
  while stack:
    i, j, lo_, hi_ = stack.pop()
    if j <= i:
      continue
    m = (i + j) // 2
    # vals[m] lies in [lo_ + (m - i), hi_ - (j - 1 - m)]
    a_, b_ = lo_ + (m - i), hi_ - (j - 1 - m)
    tot += tb_bits(b_ - a_ + 1, vals[m] - a_)
    stack.append((i, m, lo_, vals[m]))
    stack.append((m + 1, j, vals[m], hi_))
  return tot


def rice_adaptive_bits(vals):
  """adaptive Rice (k from a running mean, LOCO-I style): sum of code lengths"""
  tot, A, N = 0, 16, 1
  for v in vals:
    k = 0
    while (N << k) < A:
      k += 1
    tot += (v >> k) + 1 + k
    A += v; N += 1
    if N >= 64:
      A >>= 1; N >>= 1
  return tot


def entropy_bits(counts):
  n = sum(counts.values())
  return -sum(c * math.log2(c / n) for c in counts.values() if c)


def rice_opt_bits(vals):
  """Rice code with the best fixed parameter for the list (5 bits to store it)"""
  if not vals:
    return 0
  best = None
  for k in range(0, 31):
    t = sum((v >> k) + 1 + k for v in vals)
    best = t if best is None else min(best, t)
    if (max(vals) >> k) == 0:
      break
  return best + 5


def eg_adaptive_bits(vals):
  """exp-Golomb with an adaptive order (running mean of the values, LOCO-I style but no unbounded unary)"""
  tot, A, N = 0, 0, 0
  for v in vals:
    m = A // N if N else 0
    k = max(0, m.bit_length() - 1)
    tot += expgolomb_bits(v, k)
    A += v; N += 1
    if N >= 32:
      A >>= 1; N >>= 1
  return tot


def adaptive_symbol_bits(seq, alphabet=64, ctxs=None):
  """sequential adaptive (KT-like, +0.5) multi-symbol coding cost, optionally with a context per symbol"""
  tot = 0.0
  counts, totals = {}, {}
  for i, s in enumerate(seq):
    c = ctxs[i] if ctxs else 0
    tab = counts.setdefault(c, {})
    n = totals.get(c, 0)
    tot -= math.log2((tab.get(s, 0) + 0.5) / (n + 0.5 * alphabet))
    tab[s] = tab.get(s, 0) + 1
    totals[c] = n + 1
  return tot


def vbucket(v):
  return 0 if v == 0 else 1 if v <= 2 else 2 if v <= 4 else 3 if v <= 8 else 4 if v <= 16 else 5


def cmd_analyze(a):
  res = json.load(open(f"{a.out}/sizes.json"))
  rows = []
  for key, rec in sorted(res.items(), key=lambda kv: (kv[1]["field"], kv[1]["k"])):
    name, field = rec["field"].split("/")
    dump = f"{a.out}/{name}_{field.replace('_', '')}_{rec['k']}.txt.gz"
    if not os.path.exists(dump):
      continue
    bpc = rec["stats_z"]["bricks_per_chunk"]
    lb = int(math.ceil(math.log2(bpc)))
    chunks = {}  # (L, Sb, key, chunk) -> list of (brick, bits, bits of the same brick one group up or -1)
    exps = {}    # (L, Sb, chunk) -> list of (brick, V)
    vmap = {}    # (L, Sb, brick) -> V
    payload_bits = 0
    nstreams = 0
    with gzip.open(dump, "rt") as f:
      for line in f:
        t = line.split()
        L, Sb, Brick, V, Tk = int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4])
        exps.setdefault((L, Sb, Brick >> lb), []).append((Brick, V))
        vmap[(L, Sb, Brick)] = V
        prev = -1
        for g, b in enumerate(t[5:]):
          b = int(b)
          chunks.setdefault((L, Sb, Tk - g, Brick >> lb), []).append((Brick, b, prev))
          prev = b
          payload_bits += b
          nstreams += 1
    # v1.1 raw chunk layout
    v11 = dict(header=0, deltas=0, sizes=0, payload=0)
    alt = {"packed": 0, "size_gamma": 0, "size_rice": 0, "size_bic": 0, "size_ropt": 0, "size_eg": 0,
           "size_cond1": 0, "size_cond2": 0}
    grp = {G: 0 for G in (4, 8, 16, 64)}
    zz = lambda d: 2 * d if d >= 0 else -2 * d - 1
    for ck, lst in chunks.items():
      lst.sort()
      v11["header"] += varbyte_bits(len(lst)) + varbyte_bits(lst[0][0])
      db = sum((lst[i][0] - lst[i - 1][0] - 1) + 1 for i in range(1, len(lst)))
      v11["deltas"] += 8 * ((db + 7) // 8)
      v11["sizes"] += sum(varbyte_bits((b + 7) // 8) for _, b, _ in lst)
      v11["payload"] += sum(8 * ((b + 7) // 8) for _, b, _ in lst)
      bits = [b for _, b, _ in lst]
      alt["packed"] += sum(bits)
      alt["size_gamma"] += sum(gamma_bits(b + 1) for b in bits[:-1])
      alt["size_rice"] += rice_adaptive_bits(bits[:-1])
      alt["size_ropt"] += rice_opt_bits(bits[:-1])
      alt["size_eg"] += eg_adaptive_bits(bits[:-1])
      pref, s = [], 0
      for b in bits[:-1]:
        s += b; pref.append(s)
      alt["size_bic"] += bic_bits(pref, 0, sum(bits)) + gamma_bits(sum(bits) + 1)
      # conditional: the same brick's stream one group up (the decoder has it: decoding goes top down)
      top = [b for _, b, p in lst[:-1] if p < 0]
      r1 = [zz(b - p) for _, b, p in lst[:-1] if p >= 0]
      r2 = [zz(b - 2 * p) for _, b, p in lst[:-1] if p >= 0]
      alt["size_cond1"] += rice_opt_bits(top) + rice_opt_bits(r1)
      alt["size_cond2"] += rice_opt_bits(top) + rice_opt_bits(r2)
      for G in grp:
        gs = [sum(bits[i:i + G]) for i in range(0, len(bits), G)]
        grp[G] += rice_opt_bits(gs[:-1])
    # exponents: v1.1 = 16 bits per brick (zstd); alternatives: adaptive Rice of zigzag deltas, entropy,
    # adaptive symbol coding (per chunk, contexts: previous brick, same brick's previous subband)
    e_rice, e_ent0, e_entd, e_a0, e_aprev, e_asub = 0, 0, 0, 0, 0, 0
    from collections import Counter
    for ek, lst in exps.items():
      lst.sort()
      vs = [v for _, v in lst]
      zs = [zz(vs[i] - vs[i - 1]) for i in range(1, len(vs))]
      e_rice += 8 + rice_adaptive_bits(zs)
      e_ent0 += entropy_bits(Counter(vs))
      e_entd += entropy_bits(Counter(zs)) if zs else 0
      e_a0 += adaptive_symbol_bits(vs)
      e_aprev += adaptive_symbol_bits(vs, ctxs=[vbucket(vs[i - 1]) if i else 6 for i in range(len(vs))])
      L, Sb, _ = ek
      e_asub += adaptive_symbol_bits(vs, ctxs=[vbucket(vmap.get((L, Sb - 1, b), 0)) if Sb > 0 else 6 for b, _ in lst])
    st = rec["stats_z"]
    tot_z = rec["data_z"] + st["meta_bytes"]
    v11_raw = sum(v11.values()) / 8
    row = dict(field=rec["field"], k=rec["k"], bpv=8 * tot_z / rec["nvals"], total_z=tot_z,
               data_raw=rec["data_raw"], v11_raw_model=v11_raw, raw_plane_chunks=rec["stats_raw"]["plane_chunks"],
               zstd_gain=(rec["data_raw"] - rec["data_z"]) / rec["data_raw"],
               payload_bytes=payload_bits / 8, nstreams=nstreams,
               pad=(v11["payload"] - payload_bits) / 8, deltas=(v11["deltas"] + v11["header"]) / 8,
               sizes=v11["sizes"] / 8, exp_comp=st["exp_comp"],
               file_meta=st["chunk_sizes"] + st["chunk_addrs"] + st["meta_bytes"],
               s_gamma=alt["size_gamma"] / 8, s_rice=alt["size_rice"] / 8, s_bic=alt["size_bic"] / 8,
               s_ropt=alt["size_ropt"] / 8, s_eg=alt["size_eg"] / 8, s_cond1=alt["size_cond1"] / 8,
               s_cond2=alt["size_cond2"] / 8,
               g4=grp[4] / 8, g8=grp[8] / 8, g16=grp[16] / 8, g64=grp[64] / 8,
               e_rice=e_rice / 8, e_ent0=e_ent0 / 8, e_entd=e_entd / 8, e_a0=e_a0 / 8, e_aprev=e_aprev / 8,
               e_asub=e_asub / 8)
    rows.append(row)
  json.dump(rows, open(f"{a.out}/analysis.json", "w"), indent=1)
  hdr = ("field k bpv | pad% deltas% sizes% exp% filemeta% | zstd% | sizes: bic ropt eg cond1 cond2 g4 g8 g16 "
         "| exp: ent0 a0 aprev asub (% of the v1.1 total)")
  print(hdr)
  for r in rows:
    T = r["total_z"]
    p = lambda v: f"{100 * v / T:5.2f}"
    print(f"{r['field']:18s} {r['k']:2d} {r['bpv']:7.4f} | {p(r['pad'])} {p(r['deltas'])} "
          f"{p(r['sizes'])} {p(r['exp_comp'])} {p(r['file_meta'])} | {100 * r['zstd_gain']:5.2f} | "
          f"{p(r['s_bic'])} {p(r['s_ropt'])} {p(r['s_eg'])} {p(r['s_cond1'])} {p(r['s_cond2'])} {p(r['g4'])} "
          f"{p(r['g8'])} {p(r['g16'])} | {p(r['e_ent0'])} {p(r['e_a0'])} {p(r['e_aprev'])} {p(r['e_asub'])}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["run", "analyze"])
  ap.add_argument("--exe", default="")
  ap.add_argument("--out", required=True)
  ap.add_argument("--fields", default="")
  ap.add_argument("--ks", default="")
  ap.add_argument("--core", type=int, default=33)
  a = ap.parse_args()
  cmd_run(a) if a.cmd == "run" else cmd_analyze(a)


if __name__ == "__main__":
  main()
