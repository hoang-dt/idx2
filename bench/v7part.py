"""Compare a part decode of a v7 stream with a reference grid of the same volume.

python3 v7part.py cmp <ref.raw> <ref json> <part.raw> <part json> <f32|f64> [psnr]
  The jsons hold "from", "dims", "strd" (full-resolution coordinates, idx2V7Tool p's output; a whole decoding:
  from 0, dims = the volume, strd 1). Every sample of the part must be a sample of the reference grid. Prints
  "same" when the part equals the reference's samples bit for bit, else "DIFF max |d| ... (n differ)"; with psnr,
  the PSNR of the part against the reference samples instead (the reference's value range).
python3 v7part.py json <idx2V7Tool p output file>   the last JSON line of a run (its grid)
"""
import json
import sys

import numpy as np


def grid(path):
    g = json.loads(open(path).read())
    return [int(v) for v in g["from"]], [int(v) for v in g["dims"]], [int(v) for v in g["strd"]]


def main():
    if sys.argv[1] == "json":
        for line in open(sys.argv[2]):
            if line.startswith("{"):
                last = line.strip()
        print(last)
        return
    ref_f, ref_g, part_f, part_g, ty = sys.argv[2:7]
    psnr = len(sys.argv) > 7 and sys.argv[7] == "psnr"
    dt = np.float32 if ty == "f32" else np.float64
    rf, rn, rs = grid(ref_g)
    pf, pn, ps = grid(part_g)
    ref = np.fromfile(ref_f, dtype=dt).reshape(rn[2], rn[1], rn[0])
    part = np.fromfile(part_f, dtype=dt)
    if part.size != pn[0] * pn[1] * pn[2]:
        print("DIFF size %d != %d" % (part.size, pn[0] * pn[1] * pn[2]))
        return
    part = part.reshape(pn[2], pn[1], pn[0])
    idx = []
    for a in range(3):
        if (pf[a] - rf[a]) % rs[a] or ps[a] % rs[a] or pf[a] < rf[a]:
            print("DIFF grid: axis %d part %d+i*%d not on reference %d+i*%d" % (a, pf[a], ps[a], rf[a], rs[a]))
            return
        i0, st = (pf[a] - rf[a]) // rs[a], ps[a] // rs[a]
        last = i0 + (pn[a] - 1) * st
        if last >= rn[a]:
            print("DIFF grid: axis %d past the reference" % a)
            return
        idx.append(slice(i0, last + 1, st))
    sub = ref[idx[2], idx[1], idx[0]]
    if psnr:
        rng = float(ref.max()) - float(ref.min())
        dif = sub.astype(np.float64) - part.astype(np.float64)
        mse = float(np.mean(dif ** 2))
        if mse == 0:
            print("psnr inf (equal)")
        elif rng == 0:
            print("max |d| %.3g (a constant reference)" % float(np.max(np.abs(dif))))
        else:
            print("psnr %.2f" % (20 * np.log10(rng) - 10 * np.log10(mse)))
        return
    d = sub.view(np.uint32 if ty == "f32" else np.uint64) != part.view(np.uint32 if ty == "f32" else np.uint64)
    if not d.any():
        print("same")
    else:
        print("DIFF max |d| %.3g (%d of %d differ)" % (float(np.max(np.abs(sub.astype(np.float64) - part))), int(d.sum()), d.size))


if __name__ == "__main__":
    main()
