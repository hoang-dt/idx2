#!/usr/bin/env python3
"""Rate-distortion + speed benchmark for idx2 vs. tthresh vs. SZx on SDRBench fields.

Runs on the Linux bench host (see .claude/skills/idx2-bench). Every codec is run as a
separate process pinned to one core; input/output live on tmpfs so wall time is mostly
compute. Each result line (JSONL) holds size, bits/value, PSNR, RMSE, max error and
encode/decode wall time.

idx2 sizes: by default only the data files (bench/export_csv.py adds the metadata file from idx2_meta_bytes.json);
with env IDX2_BENCH_META=1 every file incl. the .idx2 file without its statistics text (needed for --progressive 0,
whose whole stream is the .idx2 file); such rows carry "incl_meta": true.

Example:
  python3 -I bench.py --set dev --codecs idx2 --idx2 /path/idx2App --tag base --out r.jsonl
"""
import argparse, json, math, os, shutil, subprocess, sys, time
import numpy as np

# paths (bench/env.sh): IDX2BENCH root, IDX2BENCH_HOST = suffix of the codecs' build-<host> / install-<host> dirs
ROOT = os.environ.get("IDX2BENCH", "/home/scratch.duongh_ent/idx2bench")
HOST = os.environ.get("IDX2BENCH_HOST", "marie")
DATA = os.environ.get("IDX2BENCH_DATA", f"{ROOT}/data")
EXT = f"{ROOT}/ext"
SHM = os.environ.get("IDX2BENCH_TMP", "/tmp/idx2bench")  # not /dev/shm: systemd RemoveIPC wipes it at ssh logout
# each codec's tool (bench/ext/get_codecs.sh builds them)
TOOLS = {"tthresh": f"{EXT}/tthresh/build-{HOST}/tthresh", "szx": f"{EXT}/SZx/install-{HOST}/bin/szx",
         "sz3": f"{EXT}/SZ3/install-{HOST}/bin/sz3", "sperr": f"{EXT}/SPERR/build-{HOST}/bin/sperr3d",
         "mgard": f"{EXT}/MGARD/install-{HOST}/bin/mgard-x"}

# (dataset, field, path relative to DATA, dims X Y Z (X fastest), dtype)
M = "SDRBENCH-Miranda-256x384x384"
H = "100x500x500"
N = "SDRBENCH-EXASKY-NYX-512x512x512"
S = "SDRBENCH-SCALE_98x1200x1200"
Q = "SDRBENCH-QMCPack"
FIELDS = {
  # Miranda (float64)
  "miranda/density":     (f"{M}/density.d64", (384, 384, 256), "float64"),
  "miranda/pressure":    (f"{M}/pressure.d64", (384, 384, 256), "float64"),
  "miranda/velocityx":   (f"{M}/velocityx.d64", (384, 384, 256), "float64"),
  "miranda/velocityy":   (f"{M}/velocityy.d64", (384, 384, 256), "float64"),
  "miranda/velocityz":   (f"{M}/velocityz.d64", (384, 384, 256), "float64"),
  "miranda/viscocity":   (f"{M}/viscocity.d64", (384, 384, 256), "float64"),
  "miranda/diffusivity": (f"{M}/diffusivity.d64", (384, 384, 256), "float64"),
  # Hurricane Isabel (float32)
  "hurricane/P":       (f"{H}/Pf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/TC":      (f"{H}/TCf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/U":       (f"{H}/Uf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/V":       (f"{H}/Vf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/W":       (f"{H}/Wf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QVAPOR":  (f"{H}/QVAPORf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QCLOUD":  (f"{H}/QCLOUDf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QRAIN":   (f"{H}/QRAINf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QICE":    (f"{H}/QICEf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QSNOW":   (f"{H}/QSNOWf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/QGRAUP":  (f"{H}/QGRAUPf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/CLOUD":   (f"{H}/CLOUDf48.bin.f32", (500, 500, 100), "float32"),
  "hurricane/PRECIP":  (f"{H}/PRECIPf48.bin.f32", (500, 500, 100), "float32"),
  # Nyx (float32)
  "nyx/temperature":      (f"{N}/temperature.f32", (512, 512, 512), "float32"),
  "nyx/velocity_x":       (f"{N}/velocity_x.f32", (512, 512, 512), "float32"),
  "nyx/velocity_y":       (f"{N}/velocity_y.f32", (512, 512, 512), "float32"),
  "nyx/velocity_z":       (f"{N}/velocity_z.f32", (512, 512, 512), "float32"),
  "nyx/baryon_density":   (f"{N}/baryon_density.f32", (512, 512, 512), "float32"),
  "nyx/dark_matter_density": (f"{N}/dark_matter_density.f32", (512, 512, 512), "float32"),
  # SCALE-LETKF (float32)
  "scale/T":   (f"{S}/T-98x1200x1200.f32", (1200, 1200, 98), "float32"),
  "scale/U":   (f"{S}/U-98x1200x1200.f32", (1200, 1200, 98), "float32"),
  "scale/PRES": (f"{S}/PRES-98x1200x1200.f32", (1200, 1200, 98), "float32"),
  "scale/QV":  (f"{S}/QV-98x1200x1200.f32", (1200, 1200, 98), "float32"),
  # QMCPack (float32), 115x69x69x288 -> 3D 69 x 69 x (115*288)
  "qmcpack/einspline": (f"{Q}/einspline_115_69_69_288.f32", (69, 69, 33120), "float32"),
}

SETS = {
  # small, fast set used for the optimization loop
  "dev": ["miranda/density", "miranda/velocityx", "hurricane/TC", "hurricane/U",
          "hurricane/QCLOUD", "nyx/velocity_x", "nyx/temperature", "scale/T"],
  "tiny": ["miranda/velocityx", "hurricane/TC"],
}
SETS["miranda"] = [k for k in FIELDS if k.startswith("miranda/")]
SETS["hurricane"] = [k for k in FIELDS if k.startswith("hurricane/")]
SETS["nyx"] = [k for k in FIELDS if k.startswith("nyx/")]
SETS["scale"] = [k for k in FIELDS if k.startswith("scale/")]
SETS["full"] = list(FIELDS)


def stage(key):
  """Copy a field to tmpfs with an idx2-parsable name; return (path, dims, dtype)."""
  rel, dims, dtype = FIELDS[key]
  ds, fld = key.split("/")
  fld = fld.replace("_", "")
  name = f"{ds}-{fld}-[{dims[0]}-{dims[1]}-{dims[2]}]-{'Float32' if dtype == 'float32' else 'Float64'}.raw"
  os.makedirs(f"{SHM}/data", exist_ok=True)
  dst = f"{SHM}/data/{name}"
  src = f"{DATA}/{rel}"
  if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
    shutil.copyfile(src, dst)
  return dst, dims, dtype


_cache = {}
def load(path, dtype):
  if path not in _cache:
    _cache.clear()
    _cache[path] = np.fromfile(path, dtype=dtype).astype(np.float64)
  return _cache[path]


def metrics(orig_path, dec_path, dtype):
  a = load(orig_path, dtype)
  b = np.fromfile(dec_path, dtype=dtype).astype(np.float64)
  if a.size != b.size:
    return dict(error=f"size mismatch {a.size} vs {b.size}")
  d = a - b
  rng = float(a.max() - a.min())
  mse = float(np.mean(d * d))
  rmse = math.sqrt(mse)
  psnr = 20 * math.log10(rng / rmse) if rmse > 0 else float("inf")
  return dict(psnr=psnr, rmse=rmse, maxerr=float(np.max(np.abs(d))), range=rng,
              nrmse=rmse / rng if rng > 0 else 0.0)


def run(cmd, core, env=None, cwd=None):
  full = ["taskset", "-c", str(core)] + cmd if core is not None else cmd
  t = time.perf_counter()
  p = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd)
  dt = time.perf_counter() - t
  if p.returncode != 0:
    raise RuntimeError(f"cmd failed ({p.returncode}): {' '.join(full)}\n{p.stdout.decode(errors='replace')[-2000:]}")
  return dt, p.stdout.decode(errors="replace")


def dir_bytes(d, exclude_ext=(".idx2",)):
  tot = 0
  for root, _, files in os.walk(d):
    for f in files:
      if not f.endswith(exclude_ext):
        tot += os.path.getsize(os.path.join(root, f))
  return tot


STATS_MARK = b"---------------- Statistics"


def idx2_bytes(d):
  """bytes idx2 stores: every file written; a metadata file (.idx2) without the statistics text the encoder appends
  (as idx2Bench's StoreBytes). Progressive off writes the whole stream as the .idx2 file."""
  tot = 0
  for root, _, files in os.walk(d):
    for f in files:
      p = os.path.join(root, f)
      n = os.path.getsize(p)
      if f.endswith(".idx2"):
        with open(p, "rb") as fh:
          b = fh.read()
        i = b.find(STATS_MARK)
        if i >= 0:
          while i > 0 and b[i - 1:i] in (b"\n", b"\r"):
            i -= 1
          n = i + 1  # (up to and with the last newline of the metadata)
      tot += n
  return tot


def best_of(fn, reps):
  best = None
  for _ in range(reps):
    r = fn()
    best = r if best is None else min(best, r)
  return best


# ---------------------------------------------------------------- codecs
def codec_idx2(exe, path, dims, dtype, tol, work, core, reps, extra):
  base = os.path.basename(path)
  name, field = base.split("-")[0], base.split("-")[1]
  out = f"{work}/enc"
  shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
  enc_cmd = [exe, "--encode", path, "--tolerance", repr(tol), "--out_dir", out] + extra
  enc_s = best_of(lambda: run(enc_cmd, core)[0], reps)
  nbytes = idx2_bytes(f"{out}/{name}") if os.environ.get("IDX2_BENCH_META") == "1" else dir_bytes(f"{out}/{name}")
  dec = f"{work}/dec.raw"
  dec_cmd = [exe, "--decode", f"{out}/{name}/{field}.idx2", "--in_dir", out, "--out_dir", work,
             "--out_file", "dec.raw", "--tolerance", repr(tol)]
  if "--threads" in extra:
    dec_cmd += ["--threads", extra[extra.index("--threads") + 1]]
  dec_s = best_of(lambda: run(dec_cmd, core)[0], reps)
  return nbytes, enc_s, dec_s, dec


def codec_tthresh(exe, path, dims, dtype, psnr, work, core, reps, extra, threads=1):
  env = dict(os.environ, OMP_NUM_THREADS=str(threads))
  comp = f"{work}/c.tthresh"; dec = f"{work}/dec.raw"
  t = "float" if dtype == "float32" else "double"
  enc_cmd = [exe, "-i", path, "-t", t, "-s", *map(str, dims), "-p", repr(psnr), "-c", comp]
  enc_s = best_of(lambda: run(enc_cmd, core, env)[0], reps)
  dec_cmd = [exe, "-c", comp, "-o", dec]
  dec_s = best_of(lambda: run(dec_cmd, core, env)[0], reps)
  return os.path.getsize(comp), enc_s, dec_s, dec


def codec_szx(exe, path, dims, dtype, eb, work, core, reps, extra):
  env = dict(os.environ, LD_LIBRARY_PATH=f"{EXT}/SZx/install-{HOST}/lib")
  if len(extra) > 1:
    env["OMP_NUM_THREADS"] = extra[1]
  comp = f"{work}/c.szx"; dec = f"{work}/dec.raw"
  t = "-f" if dtype == "float32" else "-d"
  mode = extra[0] if extra else "2"
  enc_cmd = [exe, "-z", comp, t, "-i", path, "-m", mode, "-3", *map(str, dims), "-M", "ABS", "-A", repr(eb)]
  enc_s = best_of(lambda: run(enc_cmd, core, env)[0], reps)
  dec_cmd = [exe, "-x", dec, t, "-s", comp, "-m", mode, "-3", *map(str, dims)]
  dec_s = best_of(lambda: run(dec_cmd, core, env)[0], reps)
  return os.path.getsize(comp), enc_s, dec_s, dec


def codec_sz3(exe, path, dims, dtype, eb, work, core, reps, extra):
  env = dict(os.environ, LD_LIBRARY_PATH=f"{EXT}/SZ3/install-{HOST}/lib:{EXT}/SZ3/install-{HOST}/lib64")
  comp = f"{work}/c.sz3"; dec = f"{work}/dec.raw"
  t = "-f" if dtype == "float32" else "-d"
  enc_cmd = [exe, t, "-i", path, "-z", comp, "-3", *map(str, dims), "-M", "ABS", repr(eb)]
  enc_s = best_of(lambda: run(enc_cmd, core, env)[0], reps)
  dec_cmd = [exe, t, "-z", comp, "-o", dec, "-3", *map(str, dims), "-M", "ABS", repr(eb)]
  dec_s = best_of(lambda: run(dec_cmd, core, env)[0], reps)
  return os.path.getsize(comp), enc_s, dec_s, dec


def codec_sperr(exe, path, dims, dtype, val, work, core, reps, extra, mode="psnr", threads=1):
  comp = f"{work}/c.sperr"; dec = f"{work}/dec.raw"
  ft = "32" if dtype == "float32" else "64"
  enc_cmd = [exe, "-c", "--ftype", ft, "--dims", *map(str, dims), f"--{mode}", repr(val),
             "--bitstream", comp, "--omp", str(threads), path] + list(extra)
  enc_s = best_of(lambda: run(enc_cmd, core)[0], reps)
  dec_cmd = [exe, "-d", "--decomp_f" if dtype == "float32" else "--decomp_d", dec, "--omp", str(threads), comp]
  dec_s = best_of(lambda: run(dec_cmd, core)[0], reps)
  return os.path.getsize(comp), enc_s, dec_s, dec


def codec_mgard(exe, path, dims, dtype, tol, work, core, reps, extra, threads=1):
  env = dict(os.environ, LD_LIBRARY_PATH=f"{EXT}/MGARD/install-{HOST}/lib:{EXT}/MGARD/install-{HOST}/lib64:"
             f"{EXT}/mgard-deps/install/lib:{EXT}/mgard-deps/install/lib64", OMP_NUM_THREADS=str(threads))
  comp = f"{work}/c.mgard"; dec = f"{work}/dec.raw"
  t = "s" if dtype == "float32" else "d"
  enc_cmd = [exe, "-z", "-i", path, "-o", comp, "-dt", t, "-dim", "3", *map(str, reversed(dims)),
             "-em", "abs", "-e", repr(tol), "-s", "0", "-l", "huffman-zstd", "-d", "serial", "-v", "0"] + list(extra)
  enc_s = best_of(lambda: run(enc_cmd, core, env)[0], reps)
  dec_cmd = [exe, "-x", "-i", comp, "-o", dec, "-d", "serial", "-v", "0"]
  dec_s = best_of(lambda: run(dec_cmd, core, env)[0], reps)
  return os.path.getsize(comp), enc_s, dec_s, dec


SPEED_SWEEPS = {  # fewer points, roughly 50-130 dB, for timing runs
  "idx2": lambda rng: [("tol", rng * 2.0 ** -k) for k in (8, 12, 16, 20)],
  "sz3": lambda rng: [("eb", rng * 2.0 ** -k) for k in (8, 12, 16, 20)],
  "sperr": lambda rng: [("psnr", float(p)) for p in (60, 80, 100, 120)],
  "tthresh": lambda rng: [("psnr", float(p)) for p in (60, 80, 100, 120)],
  "mgard": lambda rng: [("tol", rng * 2.0 ** -k) for k in (8, 12, 16, 20)],
  "szx": lambda rng: [("eb", rng * 10.0 ** -k) for k in (2, 3, 4, 5)],
}


def sweep(codec, rng):
  if codec.startswith("idx2"):
    return [("tol", rng * 2.0 ** -k) for k in range(5, 33, 3)]
  if codec == "tthresh":
    return [("psnr", float(p)) for p in range(30, 141, 10)]
  if codec == "szx":
    return [("eb", rng * 10.0 ** -k) for k in range(1, 8)]
  if codec == "sz3":
    return [("eb", rng * 2.0 ** -k) for k in range(3, 31, 3)]
  if codec == "sperr":
    return [("psnr", float(p)) for p in range(30, 151, 10)]
  if codec == "sperr-pwe":
    return [("pwe", rng * 2.0 ** -k) for k in range(3, 31, 3)]
  if codec == "mgard":
    return [("tol", rng * 2.0 ** -k) for k in range(3, 31, 3)]
  raise ValueError(codec)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--set", default="dev")
  ap.add_argument("--fields", default="")
  ap.add_argument("--codecs", default="idx2")
  ap.add_argument("--idx2", default=f"{ROOT}/bin/idx2App-cpu")
  ap.add_argument("--idx2-extra", default="", help="extra encode args for idx2, space separated")
  ap.add_argument("--tthresh", default=TOOLS["tthresh"])
  ap.add_argument("--szx", default=TOOLS["szx"])
  ap.add_argument("--szx-mode", default="2")
  ap.add_argument("--sz3", default=TOOLS["sz3"])
  ap.add_argument("--sperr", default=TOOLS["sperr"])
  ap.add_argument("--mgard", default=TOOLS["mgard"])
  ap.add_argument("--mgard-extra", default="")
  ap.add_argument("--sperr-extra", default="")
  ap.add_argument("--speed-sweep", action="store_true", help="use the short sweeps of SPEED_SWEEPS")
  ap.add_argument("--threads", type=int, default=1, help="threads for idx2 (--threads), sperr (--omp), mgard (OMP)")
  ap.add_argument("--tag", default="")
  ap.add_argument("--out", default="")
  ap.add_argument("--stage", action="store_true", help="only copy the fields to IDX2BENCH_TMP/data (the timing "
                  "sessions read them there) and print their paths")
  ap.add_argument("--core", default="20", help="core or core list for taskset (e.g. 26-31)")
  ap.add_argument("--reps", type=int, default=1)
  ap.add_argument("--kmin", type=int, default=None, help="idx2: min k in tol = range*2^-k")
  ap.add_argument("--kmax", type=int, default=None)
  ap.add_argument("--kstep", type=int, default=3)
  args = ap.parse_args()

  keys = args.fields.split(",") if args.fields else SETS[args.set]
  if args.stage:
    for key in keys:
      print(stage(key)[0])
    return
  if not args.out:
    ap.error("--out is required")
  codecs = args.codecs.split(",")
  work = f"{SHM}/work-{os.getpid()}"
  os.makedirs(work, exist_ok=True)
  try:
    with open(args.out, "a") as fo:
      for key in keys:
        path, dims, dtype = stage(key)
        a = load(path, dtype)
        rng = float(a.max() - a.min())
        nvals = a.size
        for codec in codecs:
          pts = SPEED_SWEEPS[codec.split("-")[0]](rng) if args.speed_sweep else sweep(codec, rng)
          if codec.startswith("idx2") and args.kmin is not None:
            pts = [("tol", rng * 2.0 ** -k) for k in range(args.kmin, args.kmax + 1, args.kstep)]
          for pname, pval in pts:
            try:
              if codec.startswith("idx2"):
                ex = args.idx2_extra.split() if args.idx2_extra else []
                if args.threads > 1:
                  ex += ["--threads", str(args.threads)]
                nb, es, ds, dec = codec_idx2(args.idx2, path, dims, dtype, pval, work, args.core, args.reps, ex)
              elif codec == "sz3":
                nb, es, ds, dec = codec_sz3(args.sz3, path, dims, dtype, pval, work, args.core, args.reps, [])
              elif codec in ("sperr", "sperr-pwe"):
                nb, es, ds, dec = codec_sperr(args.sperr, path, dims, dtype, pval, work, args.core, args.reps,
                                              args.sperr_extra.split() if args.sperr_extra else [],
                                              mode=pname, threads=args.threads)
              elif codec == "mgard":
                nb, es, ds, dec = codec_mgard(args.mgard, path, dims, dtype, pval, work, args.core, args.reps,
                                              args.mgard_extra.split() if args.mgard_extra else [], threads=args.threads)
              elif codec == "tthresh":
                nb, es, ds, dec = codec_tthresh(args.tthresh, path, dims, dtype, pval, work, args.core, args.reps, [],
                                                threads=args.threads)
              elif codec == "szx":
                nb, es, ds, dec = codec_szx(args.szx, path, dims, dtype, pval, work, args.core, args.reps,
                                            [args.szx_mode, str(args.threads)])
              m = metrics(path, dec, dtype)
            except Exception as e:  # keep sweeping
              print(f"FAIL {key} {codec} {pname}={pval}: {e}", file=sys.stderr)
              continue
            rec = dict(tag=args.tag or codec, codec=codec, field=key, dtype=dtype, dims=dims, param=pname,
                       value=pval, bytes=nb, bpv=8.0 * nb / nvals, ratio=nvals * a.itemsize / max(nb, 1),
                       raw_bytes=nvals * (4 if dtype == "float32" else 8), enc_s=es, dec_s=ds, **m)
            if codec.startswith("idx2") and os.environ.get("IDX2_BENCH_META") == "1":
              rec["incl_meta"] = True  # bytes include the .idx2 file (export_csv.py adds nothing)
            rec["ratio"] = rec["raw_bytes"] / max(nb, 1)
            rec["enc_mbs"] = rec["raw_bytes"] / es / 1e6
            rec["dec_mbs"] = rec["raw_bytes"] / ds / 1e6
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(f"{rec['tag']:>12} {key:22} {pname}={pval:<10.4g} bpv={rec['bpv']:8.4f} "
                  f"psnr={rec.get('psnr', float('nan')):7.2f} maxe={rec.get('maxerr', 0):.3g} "
                  f"enc={es:6.3f}s dec={ds:6.3f}s", flush=True)
  finally:
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
  main()
