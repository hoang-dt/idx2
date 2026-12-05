#!/usr/bin/env python3
"""Export the benchmark JSONL results to the two CSV files used by the report dashboard.

rd.csv:    one row per (codec, field, setting): bits/value, PSNR, ratio, max error.
speed.csv: one row per timing run: codec, threads, field, PSNR, bits/value, encode/decode MB/s.
Usage: python3 -I export_csv.py <results dir> <out dir> [speed jsonl in the results dir ...]
       (default speed_final.jsonl; speed_v12.jsonl has idx2 v1.2, the original idx2 and the other codecs timed in
       one session)
"""
import csv, glob, json, math, os, sys

R, OUT = sys.argv[1], sys.argv[2]
SPEED_FILES = sys.argv[3:] or ["speed_final.jsonl"]
os.makedirs(OUT, exist_ok=True)

# bench.py counted idx2's data files only; add the metadata file the decoder also reads
# (measured per field by meta_size.py; the statistics text the encoder appends is not counted)
META = json.load(open(os.path.join(R, "idx2_meta_bytes.json")))
META_KEY = {"idx2 v1.2": "v12", "idx2 v1.1": "v11", "idx2 (original)": "base"}


def with_meta(codec, r):
  """bytes, bits/value and ratio of a row, counting idx2's metadata file."""
  nb = r["bytes"]
  if codec in META_KEY:
    nb += META[META_KEY[codec]][r["field"]]
  nvals = r["raw_bytes"] / (4 if r["dtype"] == "float32" else 8)
  return nb, 8.0 * nb / nvals, r["raw_bytes"] / nb

# tag in the JSONL -> codec name in the report
RD_SOURCES = [
  ("v12h/rd.jsonl", {"idx2-v12": "idx2 v1.2"}),
  ("final_idx2d.jsonl", {"idx2-v11": "idx2 v1.1"}),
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

SPEED_NAMES = {"idx2": "idx2 v1.1", "idx2-v12": "idx2 v1.2", "idx2base": "idx2 (original)", "szx": "SZx",
               "sz3": "SZ3", "sperr": "SPERR", "mgard": "MGARD", "tthresh": "tthresh"}
with open(os.path.join(OUT, "speed.csv"), "w", newline="") as fo:
  w = csv.writer(fo)
  w.writerow(["codec", "threads", "field", "setting", "psnr_db", "bits_per_value", "encode_s", "decode_s",
              "encode_mb_s", "decode_mb_s", "raw_mb"])
  n = 0
  for r in (r for f in SPEED_FILES for r in rows(f)):
    name, thr = r["tag"].rsplit("-", 1)
    psnr = r.get("psnr")
    if psnr is None or not math.isfinite(psnr):
      continue
    nb, bpv, ratio = with_meta(SPEED_NAMES[name], r)
    w.writerow([SPEED_NAMES[name], int(thr.rstrip("t")), r["field"], f'{r["param"]}={r["value"]:.6g}',
                f'{psnr:.4f}', f'{bpv:.6g}', f'{r["enc_s"]:.4f}', f'{r["dec_s"]:.4f}',
                f'{r["enc_mbs"]:.2f}', f'{r["dec_mbs"]:.2f}', f'{r["raw_bytes"] / 1e6:.1f}'])
    n += 1
  print("speed rows", n)
