#!/usr/bin/env python3
"""Checks that each in-memory harness codes what the codec's own tool codes: per codec, 2 fields x 2 points, the tool
(run by bench.py's wrapper, through files) and the harness must give the same stream size and PSNR. The original
idx2: idx2App-v10 (0ce4423 with the in-memory file store, used as a plain file tool here) vs idx2BenchV10, sizes with
the metadata file (IDX2_BENCH_META=1).

usage: python3 -I bench/cbench/check.py    (paths: bench/env.sh's variables)  -> a table, then CHECK_OK / CHECK_FAIL"""
import json, os, shutil, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["IDX2_BENCH_META"] = "1"  # (sizes of the idx2 tool: every file incl. the metadata)
import bench  # noqa: E402

B = f"{bench.ROOT}/bin"
FIELDS = ["hurricane/TC", "miranda/velocityx"]  # f32, f64
# name, harness, harness param, values, relative to the value range, harness args, bench.py wrapper (exe, args)
CODECS = [
  ("sz3", "cb_sz3", "eb", [2 ** -9, 2 ** -15], True, [], lambda p, *a: bench.codec_sz3(bench.TOOLS["sz3"], p, *a, [])),
  ("szx", "cb_szx", "eb", [1e-3, 1e-4], True, ["--fast-mode", "2"],
   lambda p, *a: bench.codec_szx(bench.TOOLS["szx"], p, *a, ["2", "1"])),
  ("szx-omp", "cb_szx", "eb", [1e-3, 1e-4], True, ["--fast-mode", "4", "--threads", "16"],  # (OpenMP mode, 16 threads)
   lambda p, *a: bench.codec_szx(bench.TOOLS["szx"], p, *a, ["4", "16"])),
  ("sperr", "cb_sperr", "psnr", [80.0, 100.0], False, [],
   lambda p, *a: bench.codec_sperr(bench.TOOLS["sperr"], p, *a, [], mode="psnr", threads=1)),
  ("mgard", "cb_mgard", "tol", [2 ** -9, 2 ** -15], True, [],
   lambda p, *a: bench.codec_mgard(bench.TOOLS["mgard"], p, *a, [], threads=1)),
  ("tthresh", "cb_tthresh", "psnr", [60.0, 80.0], False, [],
   lambda p, *a: bench.codec_tthresh(bench.TOOLS["tthresh"], p, *a, [], threads=1)),
  ("idx2v10", "idx2BenchV10", "tol", [2 ** -8, 2 ** -14], True, [],
   lambda p, *a: bench.codec_idx2(f"{B}/idx2App-v10", p, *a, [])),
]


def main():
  ok = True
  work = f"{bench.SHM}/check-{os.getpid()}"
  os.makedirs(work, exist_ok=True)
  print(f"{'codec':8} {'field':18} {'value':>12} {'bytes':>10} {'tool bytes':>10} {'psnr':>9} {'tool psnr':>9}"
        f" {'enc ms':>8} {'dec ms':>8}")
  try:
    for name, harness, param, values, rel, hargs, tool in CODECS:
      for field in FIELDS:
        path, dims, dtype = bench.stage(field)
        a = bench.load(path, dtype)
        rng = float(a.max() - a.min())
        cmd = [f"{B}/{harness}", path, *map(str, dims), "f32" if dtype == "float32" else "f64", "--field", field,
               "--param", param, "--values", ",".join(repr(v) for v in values), "--rel", "1" if rel else "0",
               "--reps", "1"] + hargs
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        rows = [json.loads(l[3:]) for l in p.stdout.splitlines() if l.startswith("@@ ")]
        if len(rows) != len(values):
          print(f"{name:8} {field:18} harness FAILED ({p.returncode}): {p.stdout[-800:]}")
          ok = False
          continue
        for v, r in zip(values, rows):
          arg = v * rng if rel else v
          nb, es, ds, dec = tool(path, dims, dtype, arg, work, None, 1)
          m = bench.metrics(path, dec, dtype)
          good = not r["error"] and r["bytes"] == nb and abs(r["psnr"] - m["psnr"]) < 1e-3
          ok &= good
          print(f"{name:8} {field:18} {v:12.6g} {r['bytes']:10d} {nb:10d} {r['psnr']:9.4f} {m['psnr']:9.4f}"
                f" {r['enc_ms']:8.1f} {r['dec_ms']:8.1f} {'ok' if good else 'DIFF ' + r['error']}")
  finally:
    shutil.rmtree(work, ignore_errors=True)
  print("CHECK_OK" if ok else "CHECK_FAIL")
  sys.exit(0 if ok else 1)


main()
