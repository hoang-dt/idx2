#!/usr/bin/env python3
"""Size-table study for the idx2 GPU container: cost in bytes of the per-unit offset information under
several encodings (current per-(chunk,plane) fixed width; per-unit totals with fixed width / BIC / Rice).
Input: results/gpusizes/<field>.<eb>.bin = u32 sizes[NUnits*32] (bits per plane) + u8 exps[NUnits]."""
import glob, os, sys
import numpy as np

MaxNP = 32


def gamma_bits(x):  # x >= 1
    return 2 * int(np.floor(np.log2(x))) + 1


def bsbin_bits(v, r):  # value in [1, r], bottom-short minimal binary
    if r <= 1:
        return 0
    k = int(r - 1).bit_length()  # bits for r values: ceil(log2 r)
    short = (1 << k) - r
    return k - 1 if v <= short else k


def bic_bits(leaves):
    """Teuhola sequential BIC as in new-codec (leaves >= 1); returns bits"""
    n = len(leaves)
    if n == 0:
        return 0
    t = [0] * (2 * n - 1)
    t[n - 1:] = leaves
    for p in range(n - 2, -1, -1):
        t[p] = t[2 * p + 1] + t[2 * p + 2] - 1
    b = gamma_bits(t[0])
    for p in range(n - 1):
        par, l, r = t[p], t[2 * p + 1], t[2 * p + 2]
        v = (r - l + 1) if l <= r else (l - r)
        b += bsbin_bits(v, par)
    return b


def zz(d):
    return (d << 1) ^ (d >> 63) if False else (2 * d if d >= 0 else -2 * d - 1)


def rice_bits(vals):
    """best Rice parameter for the group: 5 bits for k + sum(q + 1 + k)"""
    v = np.asarray(vals, dtype=np.int64)
    if len(v) == 0:
        return 0
    best = None
    for k in range(0, 31):
        b = int(np.sum((v >> k) + 1 + k))
        best = b if best is None else min(best, b)
    return best + 5


def egk_bits(vals):
    """best exp-Golomb parameter for the group (5 bits for k)"""
    v = np.asarray(vals, dtype=np.int64)
    best = None
    for k in range(0, 31):
        q = (v >> k) + 1
        b = int(np.sum(2 * np.floor(np.log2(q)).astype(np.int64) + 1 + k))
        best = b if best is None else min(best, b)
    return best + 5


def study(fn, NU_hint=None):
    raw = np.fromfile(fn, dtype=np.uint8)
    NU = len(raw) // (MaxNP * 4 + 1)
    s = np.frombuffer(raw[:NU * MaxNP * 4].tobytes(), dtype=np.uint32).reshape(NU, MaxNP).astype(np.int64)
    e = raw[NU * MaxNP * 4:].astype(np.int64)
    tot = s.sum(1)
    nz = e > 0
    payload = tot.sum() / 8
    out = {"units": NU, "nonempty": int(nz.sum()), "payload": payload}
    out["exps_raw"] = NU
    # exps: 5 bits each (fixed) / BIC of exps+1 per 64 / delta-zigzag Rice per 64
    for G in (64, 256):
        bb = 0
        for g in range(0, NU, G):
            bb += bic_bits(list(e[g:g + G] + 1))
        out["exps_bic%d" % G] = bb / 8
    # unit totals, nonempty units only (exps tell which)
    t = tot[nz]
    out["tot_fixed32"] = 4 * len(t)
    w = int(t.max()).bit_length() if len(t) else 0
    out["tot_fixedglobal"] = w * len(t) / 8
    for G in (32, 64, 128, 256):
        bb = br = be = bd = 0
        for g in range(0, len(t), G):
            grp = t[g:g + G]
            bb += bic_bits(list(grp + 1))
            br += rice_bits(grp)
            be += egk_bits(grp)
            d = [int(grp[0])] + [zz(int(grp[i]) - int(grp[i - 1])) for i in range(1, len(grp))]
            bd += bic_bits([x + 1 for x in d])
        out["tot_bic%d" % G] = bb / 8
        out["tot_rice%d" % G] = br / 8
        out["tot_egk%d" % G] = be / 8
        out["tot_bicdelta%d" % G] = bd / 8
    # sequentially decoded groups of G units (any units, in unit order): only one size per group is stored
    for G in (4, 8, 16, 32):
        gs = np.add.reduceat(tot, np.arange(0, NU, G))
        gs = gs[gs > 0]
        bb = 0
        for g in range(0, len(gs), 64):
            bb += bic_bits(list(gs[g:g + 64] + 1))
        out["grp%d_bic" % G] = bb / 8
    # conditional on exponent: Rice per (group, exponent class) approximated by sorting? keep simple: entropy floor
    vals, cnt = np.unique(t, return_counts=True)
    p = cnt / cnt.sum()
    out["tot_entropy0"] = float(-(cnt * np.log2(p)).sum() / 8)
    # entropy of totals conditioned on exponent (what an exp-conditioned coder could reach)
    H = 0
    for E in np.unique(e[nz]):
        tt = tot[(e == E)]
        v, c = np.unique(tt, return_counts=True)
        H += -(c * np.log2(c / c.sum())).sum()
    out["tot_entropy_given_exp"] = H / 8
    return out


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "/home/scratch.duongh_ent/idx2bench/results/gpusizes"
    for fn in sorted(glob.glob(d + "/*.bin")):
        o = study(fn)
        keys = ["units", "nonempty", "payload", "exps_raw", "exps_bic64", "exps_bic256", "tot_fixed32", "tot_fixedglobal",
                "tot_bic64", "tot_bic256", "tot_bicdelta64", "tot_rice64", "tot_rice256", "tot_egk64", "tot_entropy0",
                "tot_entropy_given_exp", "grp4_bic", "grp8_bic", "grp16_bic", "grp32_bic"]
        print(os.path.basename(fn), " ".join("%s=%.0f" % (k, o[k]) for k in keys), flush=True)
