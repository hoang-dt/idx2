"""Random part checks of v7 streams (progressive off), many small regions at the faces and corners.

python3 v7partstress.py <idx2V7Tool> <stream.v7> <nx> <ny> <nz> <f32|f64> <ref prefix> <downsamplings> <n> <seed>
        [--threads 1,16] [--reps 1] [--gpu <idx2App> [--gpu-ref <idx2App>]] [--work <dir>]

Per downsampling "dx_dy_dz" (comma separated), the reference is <ref prefix>-dx_dy_dz-whole.raw with its .json grid
(bench/v7part.sh's whole parts: at 0_0_0 the whole decode). n regions per downsampling: per axis a size of 1 to 96
(mostly small) and a place flush with a face, a few samples off a face, or anywhere. Each region is decoded by
idx2V7Tool p at each thread count and compared bit for bit with the reference's samples (--reps r: decoded r times
in one process, the last decode's samples compared: the decoder's per-process caches hit from the second). With
--gpu, idx2App
--decode --gpu decodes the same region: compared with the CPU part (max |d| / the data's range: the full-resolution
reference's, as a coarse reference of one sample has none) and, with --gpu-ref (another
build's idx2App), bit for bit with that build's GPU part. Prints the failures and a count line.
"""
import json
import os
import random
import subprocess
import sys

import numpy as np


def grid_of(text):
    last = None
    for line in text.splitlines():
        if line.startswith("{"):
            last = line.strip()
    g = json.loads(last)
    return [int(v) for v in g["from"]], [int(v) for v in g["dims"]], [int(v) for v in g["strd"]]


def sub_of(ref, rg, pg):
    rf, rn, rs = rg
    pf, pn, ps = pg
    idx = []
    for a in range(3):
        if (pf[a] - rf[a]) % rs[a] or ps[a] % rs[a] or pf[a] < rf[a]:
            return None
        i0, st = (pf[a] - rf[a]) // rs[a], ps[a] // rs[a]
        last = i0 + (pn[a] - 1) * st
        if last >= rn[a]:
            return None
        idx.append(slice(i0, last + 1, st))
    return ref[idx[2], idx[1], idx[0]]


def region(rng, n):
    lo, hi = [], []
    for a in range(3):
        N = n[a]
        s = min(N, rng.choice([1, 1, 2, 3, 4, 5, 7, 9, 12, 16, 17, 24, 31, 33, 40, 48, 64, 65, 80, 96]))
        mode = rng.random()
        if mode < 0.3:
            f = rng.choice([0, 0, 0, 1, 2, 3, 5, 8, 13, 21, 34])
        elif mode < 0.6:
            f = N - s - rng.choice([0, 0, 0, 1, 2, 3, 5, 8, 13, 21, 34])
        else:
            f = rng.randrange(0, max(1, N - s + 1))
        f = max(0, min(N - s, f))
        lo.append(f)
        hi.append(f + s - 1)
    return lo, hi


def main():
    a = sys.argv[1:]
    opts = {"--threads": "1", "--reps": "1", "--gpu": None, "--gpu-ref": None, "--work": "/tmp/idx2bench/v7stress"}
    pos = []
    i = 0
    while i < len(a):
        if a[i] in opts:
            opts[a[i]] = a[i + 1]
            i += 2
        else:
            pos.append(a[i])
            i += 1
    tool, stream, nx, ny, nz, ty, refp, dss, nreg, seed = pos
    n = [int(nx), int(ny), int(nz)]
    dt = np.float32 if ty == "f32" else np.float64
    rng = random.Random(int(seed))
    work = opts["--work"]
    os.makedirs(work, exist_ok=True)
    gpuenv = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=os.environ.get("GPUDEV", "1"))
    ok = bad = gok = gbad = gsame = gdiff = 0
    gmax = 0.0
    # (the data's range for the relative differences: the full-resolution reference's; a coarse reference may be one
    # sample, whose range 0 made an absolute difference read as a fraction of the range)
    r0 = "%s-0_0_0-whole.raw" % refp
    drng = None
    if os.path.exists(r0):
        a0 = np.fromfile(r0, dtype=dt)
        drng = float(a0.max()) - float(a0.min())
    for ds in dss.split(","):
        rf = "%s-%s-whole.raw" % (refp, ds)
        rg_ = json.loads(open(rf + ".json").read())
        rg = [int(v) for v in rg_["from"]], [int(v) for v in rg_["dims"]], [int(v) for v in rg_["strd"]]
        ref = np.fromfile(rf, dtype=dt).reshape(rg[1][2], rg[1][1], rg[1][0])
        rngv = drng or (float(ref.max()) - float(ref.min())) or float(np.abs(ref).max()) or 1.0
        dsl = ds.split("_")
        for _ in range(int(nreg)):
            lo, hi = region(rng, n)
            tag = "ds %s first %s last %s" % (ds, lo, hi)
            cpu = None
            for th in opts["--threads"].split(","):
                out = os.path.join(work, "p.raw")
                r = subprocess.run([tool, "p", stream, out] + [str(v) for v in lo + hi] + dsl + [th, opts["--reps"]],
                                   capture_output=True, text=True)
                if r.returncode:
                    print("FAIL %s %st: %s" % (tag, th, (r.stdout + r.stderr).strip().splitlines()[-1:]))
                    bad += 1
                    continue
                pg = grid_of(r.stdout + r.stderr)
                part = np.fromfile(out, dtype=dt).reshape(pg[1][2], pg[1][1], pg[1][0])
                sub = sub_of(ref, rg, pg)
                if sub is None:
                    print("FAIL %s %st: grid %s not on the reference" % (tag, th, pg))
                    bad += 1
                elif np.array_equal(sub.view(np.uint8), part.view(np.uint8)):
                    ok += 1
                    cpu = (part, pg)
                else:
                    d = np.abs(sub.astype(np.float64) - part.astype(np.float64))
                    print("DIFF %s %st: max |d| %.3g (%.3g of the range), %d of %d differ" %
                          (tag, th, d.max(), d.max() / rngv, int((d > 0).sum()), d.size))
                    bad += 1
            if not opts["--gpu"] or cpu is None:
                continue
            gouts = []
            for app, name in ((opts["--gpu"], "pg.raw"), (opts["--gpu-ref"], "pgr.raw")):
                if not app:
                    continue
                path = os.path.join(work, name)
                if os.path.exists(path):
                    os.remove(path)
                subprocess.run([app, "--decode", stream, "--gpu", "--first"] + [str(v) for v in lo] + ["--last"] +
                               [str(v) for v in hi] + ["--downsampling"] + dsl + ["--out_dir", work, "--out_file", name],
                               capture_output=True, text=True, env=gpuenv)
                gouts.append(np.fromfile(path, dtype=dt) if os.path.exists(path) else None)
            g = gouts[0]
            part, pg = cpu
            if g is None or g.size != part.size:
                print("GPU FAIL %s: %s" % (tag, "no output" if g is None else "size %d != %d" % (g.size, part.size)))
                gbad += 1
                continue
            d = float(np.max(np.abs(g.astype(np.float64) - part.reshape(-1).astype(np.float64))))
            rel = d / rngv
            gmax = max(gmax, rel)
            if rel > 1e-5:
                print("GPU DIFF %s: max |d| %.3g of the range vs the CPU part" % (tag, rel))
                gbad += 1
            else:
                gok += 1
            if len(gouts) > 1:
                gr = gouts[1]
                if gr is not None and gr.size == g.size and np.array_equal(gr.view(np.uint8), g.view(np.uint8)):
                    gsame += 1
                else:
                    gdiff += 1
                    dd = float(np.max(np.abs(g.astype(np.float64) - gr.astype(np.float64)))) / rngv \
                        if gr is not None and gr.size == g.size else float("nan")
                    print("GPU vs ref build %s: differ (max |d| %.3g of the range)" % (tag, dd))
    print("cpu same %d DIFF %d | gpu ok %d DIFF %d (max |d| %.3g of the range) | gpu = ref build %d, differ %d" %
          (ok, bad, gok, gbad, gmax, gsame, gdiff))


if __name__ == "__main__":
    main()
