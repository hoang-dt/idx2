# Region-of-interest decode study: bytes read and time, idx2 v1.1 (global transform) vs the original idx2.
import subprocess, numpy as np, re, os, sys, time, shutil, json
S = "/home/scratch.duongh_ent/idx2bench"
X, XB = S + "/bin/idx2App-fast5", S + "/bin/idx2App-base"
D, T = "/tmp/idx2bench/data", "/tmp/idx2bench/roi"
core = sys.argv[1]
shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
FIELDS = [("miranda", "velocityx", (384, 384, 256), "float64"), ("nyx", "temperature", (512, 512, 512), "float32"),
          ("hurricane", "TC", (500, 500, 100), "float32"), ("scale", "T", (1200, 1200, 98), "float32")]

def run(cmd):
  t = time.perf_counter()
  p = subprocess.run(["taskset", "-c", core] + cmd, capture_output=True, text=True)
  return time.perf_counter() - t, p.stdout + p.stderr

def best(cmd, n=2):
  return min(run(cmd)[0] for _ in range(n))

def bytes_read(cmd, encdir):
  log = T + "/st.log"
  subprocess.run(["taskset", "-c", core, "strace", "-f", "-e", "trace=openat,read,pread64,close", "-o", log] + cmd,
                 capture_output=True)
  fds, total, files = {}, 0, set()
  for line in open(log, errors="replace"):
    m = re.search(r'openat\(AT_FDCWD, "([^"]+)".*\) = (\d+)$', line.strip())
    if m:
      if m.group(1).startswith(encdir):
        fds[m.group(2)] = m.group(1)
      continue
    m = re.search(r'\b(?:read|pread64)\((\d+),.*\) = (\d+)$', line.strip())
    if m:
      if m.group(1) in fds:
        total += int(m.group(2)); files.add(fds[m.group(1)])
      continue
    m = re.search(r'\bclose\((\d+)\)', line)
    if m:
      fds.pop(m.group(1), None)
  return total, len(files)

def du(p):
  return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)

out = []
for name, field, dims, dt in FIELDS:
  src = f"{D}/{name}-{field}-[{dims[0]}-{dims[1]}-{dims[2]}]-{'Float64' if dt == 'float64' else 'Float32'}.raw"
  a = np.fromfile(src, dtype=dt)
  tol = float(a.max() - a.min()) * 2.0 ** -16
  for ver, exe in (("v1.1", X), ("orig", XB)):
    enc = f"{T}/{ver}-{name}"
    run([exe, "--encode", src, "--tolerance", repr(tol), "--out_dir", enc])
    meta = f"{enc}/{name}/{field}.idx2"
    total = du(f"{enc}/{name}")
    dec = lambda extra, of: [exe, "--decode", meta, "--in_dir", enc, "--out_dir", T, "--out_file", of, "--tolerance", repr(tol)] + extra
    fb, ff = bytes_read(dec([], "full.raw"), enc)
    ft = best(dec([], "full.raw"))
    full = np.fromfile(f"{T}/full.raw", dtype=dt).reshape(dims[2], dims[1], dims[0])
    rec = dict(field=f"{name}/{field}", ver=ver, stored=total, full_read=fb, full_files=ff, full_s=round(ft, 3), rois=[])
    for n in (32, 64, 128):
      f3 = [max(0, ((d // 2 - n // 2) // 32) * 32) for d in dims]
      l3 = [min(d - 1, f + n - 1) for d, f in zip(dims, f3)]
      ex = ["--first"] + [str(v) for v in f3] + ["--last"] + [str(v) for v in l3]
      rb, rf = bytes_read(dec(ex, "roi.raw"), enc)
      rt = best(dec(ex, "roi.raw"))
      r = np.fromfile(f"{T}/roi.raw", dtype=dt)
      crop = full[f3[2]:l3[2] + 1, f3[1]:l3[1] + 1, f3[0]:l3[0] + 1].ravel()
      md = float(np.abs(crop.astype(float) - r.astype(float)).max()) if r.size == crop.size else None
      rec["rois"].append(dict(n=n, first=f3, last=l3, read=rb, files=rf, s=round(rt, 3), size_ok=r.size == crop.size, maxdiff_vs_full=md))
    print(json.dumps(rec), flush=True)
    out.append(rec)
    shutil.rmtree(enc, ignore_errors=True)
json.dump(out, open(S + "/results/roi_study.json", "w"), indent=1)
print("ROI_DONE")
