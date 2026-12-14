#!/usr/bin/env python3
"""Export the benchmark JSONL results to the two CSV files used by the report dashboard.

rd.csv:    one row per (codec, field, setting): bits/value, PSNR, ratio, max error.
speed.csv: one row per timing run: codec, threads, field, PSNR, bits/value, encode/decode MB/s.
Usage: python3 -I export_csv.py <results dir> <out dir> [speed jsonl in the results dir ...]
       (default fig/cpu_mem.jsonl: master's two idx2 modes, the original idx2 and the other codecs timed in memory,
       bench/cbench/speed.sh: library calls only, no file I/O, the same rules for every codec; its 16-thread points,
       timed in rounds under several OpenMP settings (wait policy, optionally + thread binding: "passive+close"),
       keep the best over the rounds, then each codec its fastest setting (speed_policy.json: the settings' scores
       and the spread of the rounds). Earlier whole-command sessions
       (bench/run_speed.sh, incl. I/O and process start): speed_v12.jsonl (idx2 v1.2), speed_final.jsonl (v1.1))
idx2 is master's: progressive on (format 1.2) and progressive off (stream v7; sessions before it: stream v6, idx2Bench
mode cpu6), swept with IDX2_BENCH_META=1 (rows with "incl_meta": the bytes already include the .idx2 file).
"""
import collections, csv, glob, json, math, os, sys

R, OUT = sys.argv[1], sys.argv[2]
SPEED_FILES = sys.argv[3:] or ["fig/cpu_mem.jsonl"]
os.makedirs(OUT, exist_ok=True)

# earlier bench.py runs counted idx2's data files only: add the metadata file the decoder also reads (measured per
# field by meta_size.py; the statistics text the encoder appends is not counted). Rows with "incl_meta" (bench.py
# with IDX2_BENCH_META=1, every run of bench/repro.sh) already count it.
_meta = os.path.join(R, "idx2_meta_bytes.json")
META = json.load(open(_meta)) if os.path.exists(_meta) else {}
META_KEY = {"idx2 v1.2": "v12", "idx2 v1.1": "v11", "idx2 (original)": "base"}


def with_meta(codec, r):
  """bytes, bits/value and ratio of a row, counting idx2's metadata file."""
  nb = r["bytes"]
  if codec in META_KEY and not r.get("incl_meta"):
    nb += META[META_KEY[codec]][r["field"]]
  nvals = r["raw_bytes"] / (4 if r["dtype"] == "float32" else 8)
  return nb, 8.0 * nb / nvals, r["raw_bytes"] / nb

# tag in the JSONL -> codec name in the report; the first source of a (codec, field, setting) wins: the sweeps of
# bench/repro.sh (fig/rd_*.jsonl), then the earlier runs' files (same codec builds)
RD_SOURCES = [
  ("fig/rd_on.jsonl", {"idx2-on": "idx2 progressive on"}),
  ("fig/rd_off.jsonl", {"idx2-off": "idx2 progressive off"}),
  ("fig/rd_v10.jsonl", {"idx2-v10": "idx2 (original)"}),
  ("fig/rd_sperr.jsonl", {"sperr": "SPERR"}),
  ("fig/rd_sz3.jsonl", {"sz3": "SZ3"}),
  ("fig/rd_mgard.jsonl", {"mgard": "MGARD"}),
  ("fig/rd_tthresh.jsonl", {"tthresh": "tthresh"}),
  ("fig/rd_szx.jsonl", {"szx": "SZx"}),
  ("ref_idx2_*.jsonl", {"idx2-base": "idx2 (original)"}),
  ("full_base.jsonl", {"idx2-base": "idx2 (original)"}),
  ("ref_tthresh_*.jsonl", {"tthresh": "tthresh"}),
  ("full_tthresh.jsonl", {"tthresh": "tthresh"}),
  ("ref_szx_*.jsonl", {"szx": "SZx"}),
  ("full_szx.jsonl", {"szx": "SZx"}),
  ("final_sperr.jsonl", {"sperr": "SPERR"}),
  ("final_sz3.jsonl", {"sz3": "SZ3"}),
  ("final_mgard.jsonl", {"mgard": "MGARD"}),
]
DATASET = {"miranda": "Miranda", "hurricane": "Hurricane Isabel", "nyx": "Nyx", "scale": "SCALE-LETKF",
           "qmcpack": "QMCPack"}


def rows(pattern):
  for f in sorted(glob.glob(os.path.join(R, pattern))):
    with open(f) as fh:
      for line in fh:
        line = line.strip()
        if line:
          yield json.loads(line)


seen = set()
with open(os.path.join(OUT, "rd.csv"), "w", newline="") as fo:
  w = csv.writer(fo)
  w.writerow(["codec", "dataset", "field", "dtype", "setting", "bits_per_value", "psnr_db", "ratio",
              "max_error", "range"])
  n = 0
  for pattern, tags in RD_SOURCES:
    for r in rows(pattern):
      codec = tags.get(r.get("tag"))
      psnr = r.get("psnr")
      if not codec or psnr is None or not math.isfinite(psnr) or psnr > 200 or r["bpv"] <= 0:
        continue
      key = (codec, r["field"], r["param"], round(r["value"], 12))
      if key in seen:
        continue
      seen.add(key)
      ds, fld = r["field"].split("/")
      nb, bpv, ratio = with_meta(codec, r)
      w.writerow([codec, DATASET[ds], r["field"], r["dtype"], f'{r["param"]}={r["value"]:.6g}',
                  f'{bpv:.6g}', f'{psnr:.4f}', f'{ratio:.6g}', f'{r["maxerr"]:.6g}',
                  f'{r["range"]:.6g}'])
      n += 1
  print("rd rows", n)

SPEED_NAMES = {"idx2on": "idx2 progressive on", "idx2off": "idx2 progressive off", "idx2base": "idx2 (original)",
               "szx": "SZx", "sz3": "SZ3", "sperr": "SPERR", "mgard": "MGARD", "tthresh": "tthresh",
               "idx2": "idx2 v1.1", "idx2-v12": "idx2 v1.2"}  # (the last two: earlier sessions' tags)
# in-memory sessions (bench/cbench/speed.sh): run tag prefix (mode for idx2Bench rows) -> codec name; "idx2B" rows
# (a second idx2 pass, run-to-run check) are skipped
MEM_NAMES = {("idx2", "cpu12"): "idx2 progressive on", ("idx2", "cpu7"): "idx2 progressive off",
             ("idx2", "cpu6"): "idx2 progressive off",  # (stream v6: sessions before stream v7)
             "v10": "idx2 (original)", "szx": "SZx", "sz3": "SZ3", "sperr": "SPERR", "mgard": "MGARD",
             "tthresh": "tthresh"}


def mem_row(r):
  """a row of an in-memory session (idx2Bench or bench/cbench harness; sizes include idx2's metadata file) ->
  ((codec, threads, field, setting), {bytes, psnr, bpv, enc_s, dec_s, raw}), or None"""
  name, thr = r["run"].rsplit("-", 1)
  codec = MEM_NAMES.get((name, r["mode"])) or MEM_NAMES.get(name)
  if not codec or r.get("error") or not math.isfinite(r["psnr"]):
    return None
  field = r["field"] if "/" in r["field"] else r["field"].replace("-", "/", 1)
  setting = f'tol=2^-{r["k"]}' if "k" in r else f'{r["param"]}={r["value"]:.6g}'
  raw = r["raw_bytes"]
  return (codec, int(thr.rstrip("t")), field, setting), dict(
    bytes=r["bytes"], psnr=r["psnr"], bpv=8.0 * r["bytes"] / (raw / (8 if r["f64"] else 4)), enc_s=r["enc_ms"] / 1e3,
    dec_s=r["dec_ms"] / 1e3, raw=raw)


def best_of_rounds(mem):
  """mem: [(omp policy, key, value)]; 16-thread points are timed in several rounds (bench/cbench/speed.sh): a point
  keeps its best encode and its best decode time over the rounds (each round: a warm-up then the best of REPS), as
  the runs of one invocation do. Returns ({(policy, key): value}, {"codec threads policy": spread of the rounds}):
  per point the larger of the encode and decode ratios; second_over_best = how closely another round reproduces
  the best time, slowest_over_best = the worst round (a round that met another user's job)."""
  by = collections.defaultdict(list)
  for pol, key, v in mem:
    by[(pol, key)].append(v)
  out, second, slowest = {}, collections.defaultdict(list), collections.defaultdict(list)
  for (pol, key), vs in by.items():
    if len({v["bytes"] for v in vs}) > 1:
      sys.exit(f"stream size changed between rounds: {pol} {key} {[v['bytes'] for v in vs]}")
    out[(pol, key)] = dict(vs[0], enc_s=min(v["enc_s"] for v in vs), dec_s=min(v["dec_s"] for v in vs),
                           rounds=len(vs))
    if len(vs) > 1:
      t = [sorted(v[k] for v in vs) for k in ("enc_s", "dec_s")]
      name = f"{key[0]} {key[1]}t {pol}"
      second[name].append(max(x[1] / x[0] for x in t))
      slowest[name].append(max(x[-1] / x[0] for x in t))
  med = lambda v: round(sorted(v)[len(v) // 2], 3)
  notes = {k: dict(points=len(v), median_second_over_best=med(v), max_second_over_best=round(max(v), 3),
                   median_slowest_over_best=med(slowest[k]), max_slowest_over_best=round(max(slowest[k]), 3))
           for k, v in sorted(second.items())}
  return out, notes


def mbs(v, k):
  return v["raw"] / 1e6 / v[k]


def pick_policies(best):
  """best: {(omp setting, (codec, threads, field, setting)): value}. A codec timed under several OpenMP settings
  (16-thread runs) keeps the points of its faster one: the larger geometric mean of sqrt(encode MB/s x decode MB/s)
  over the points timed under every policy. Returns (rows, {"codec threads": {policy: score, "chosen": policy}})."""
  by = collections.defaultdict(dict)  # (codec, threads) -> policy -> {(field, setting): value}
  for (pol, key), v in sorted(best.items()):
    by[key[:2]].setdefault(pol, {})[key] = v
  out, notes = [], {}
  for (codec, thr), pols in sorted(by.items()):
    chosen = next(iter(pols))
    if len(pols) > 1:
      common = set.intersection(*({k[2:] for k in p} for p in pols.values()))
      score = {p: math.exp(sum(0.5 * (math.log(mbs(rs[(codec, thr) + k], "enc_s")) +
                                      math.log(mbs(rs[(codec, thr) + k], "dec_s"))) for k in common)
                           / max(1, len(common))) for p, rs in pols.items()}
      chosen = max(score, key=score.get)
      notes[f"{codec} {thr}t"] = dict(score, points=len(common), chosen=chosen)
    for key, v in sorted(pols[chosen].items()):
      out.append([*key, f'{v["psnr"]:.4f}', f'{v["bpv"]:.6g}', f'{v["enc_s"]:.4f}', f'{v["dec_s"]:.4f}',
                  f'{mbs(v, "enc_s"):.2f}', f'{mbs(v, "dec_s"):.2f}', f'{v["raw"] / 1e6:.1f}'])
  return out, notes


with open(os.path.join(OUT, "speed.csv"), "w", newline="") as fo:
  w = csv.writer(fo)
  w.writerow(["codec", "threads", "field", "setting", "psnr_db", "bits_per_value", "encode_s", "decode_s",
              "encode_mb_s", "decode_mb_s", "raw_mb"])
  n = 0
  mem = []
  for r in (r for f in SPEED_FILES for r in rows(f)):
    if "run" in r:
      kv = mem_row(r)
      if kv:
        mem.append((r.get("omp", "default"), *kv))
      continue
    name, thr = r["tag"].rsplit("-", 1)
    psnr = r.get("psnr")
    if name not in SPEED_NAMES:  # (e.g. idx2onB: a second pass, run-to-run check only)
      continue
    if psnr is None or not math.isfinite(psnr):
      continue
    nb, bpv, ratio = with_meta(SPEED_NAMES[name], r)
    w.writerow([SPEED_NAMES[name], int(thr.rstrip("t")), r["field"], f'{r["param"]}={r["value"]:.6g}',
                f'{psnr:.4f}', f'{bpv:.6g}', f'{r["enc_s"]:.4f}', f'{r["dec_s"]:.4f}',
                f'{r["enc_mbs"]:.2f}', f'{r["dec_mbs"]:.2f}', f'{r["raw_bytes"] / 1e6:.1f}'])
    n += 1
  if mem:
    best, spread = best_of_rounds(mem)
    kept, notes = pick_policies(best)
    for row in kept:
      w.writerow(row)
    n += len(kept)
    with open(os.path.join(OUT, "speed_policy.json"), "w") as fp:
      json.dump(dict(notes, rounds=spread), fp, indent=1)
    for k, v in notes.items():
      print("OpenMP setting", k, v)
    for k, v in spread.items():
      print("rounds", k, v)
  print("speed rows", n)
