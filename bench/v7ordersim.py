"""Simulate the brick order of stream v7 for parts (regions / resolutions).

python3 -I v7ordersim.py <unit dump> [orders] [seed] [plan]
  <unit dump>: IDX2V7_UNITDUMP=<file> idx2V7Tool c ... (per plan unit: level, brick x y z, subband, symbols, leaves,
  tail bits). For each brick order (comma-separated; default raster,morton,hilbert,tile2,tile4) the warps are cut as
  the CPU encoder cuts them (one per 32768 symbols, shared by the levels by cost, cuts at brick / column starts
  nearest the cost targets), then for each part (PlanPart's windows, whole bricks, coarsest level whole, separable
  axes whole; plan "m4" (default): PR #17's boxes, margin 4 and the face rule, no margin along non-lifted axes;
  "m12": master c43157c's margin 12) the warps it decodes: their number and their share of the decoding work (the cut cost:
  symbols, coefficients / 4). Order "ideal": the floor of any order (a warp per brick: only the bricks of the windows);
  "<order>@<k>": k times the warps (one per 32768 / k symbols). Parts: central and random boxes of 32 / 64 / 128, random x / y / z slices, the
  central eighth, downsampling 1 1 1 (whole) and the eighth at 1 1 1. Means over 24 random positions.
"""
import random
import sys
from bisect import bisect_left

MARGIN = 12


def spread(v, k):
    r = 0
    b = 0
    while v >> b:
        r |= ((v >> b) & 1) << (k * b)
        b += 1
    return r


def hilbert_index(coords, bits):
    """Skilling's transposed Hilbert index of n-dimensional integer coordinates (bits per axis)."""
    x = list(coords)
    n = len(x)
    m = 1 << (bits - 1)
    q = m
    while q > 1:
        p = q - 1
        for i in range(n):
            if x[i] & q:
                x[0] ^= p
            else:
                t = (x[0] ^ x[i]) & p
                x[0] ^= t
                x[i] ^= t
        q >>= 1
    for i in range(1, n):
        x[i] ^= x[i - 1]
    t = 0
    q = m
    while q > 1:
        if x[n - 1] & q:
            t ^= q - 1
        q >>= 1
    for i in range(n):
        x[i] ^= t
    h = 0
    for b in range(bits - 1, -1, -1):
        for i in range(n):
            h = (h << 1) | ((x[i] >> b) & 1)
    return h


def v12_order_string(nb, tf, separable):
    """v1.2's brick order of a level (idx2Common.cpp ComputeGlobalBricksOrder + Wavelet.cpp DecodeTransformOrder): the
    axes ('X', 'Y', 'Z') of a brick index's bits, most significant first. nb: the level's bricks, tf: the transformed
    axes (bools), separable: any separable axis"""
    log = [(n - 1).bit_length() for n in nb]  # (Log2Ceil)
    if separable:
        mins = [log[a] for a in range(3) if tf[a]]
        mn = min(mins) if mins else 0
    else:
        mn = min(log)
    left = [log[a] - (mn if tf[a] else 0) for a in range(3)]
    tmpl = []
    for a in range(3):
        if not tf[a]:
            while left[a] > 0:
                tmpl.append(a)
                left[a] -= 1
            left[a] -= 1
    while any(v > 0 for v in left):
        for a in range(3):
            if left[a] > 0:
                tmpl.append(a)
            left[a] -= 1
    if tmpl:
        tmpl.append(3)
    tmpl += [a for a in range(3) if tf[a]] + [3, 3]
    n3 = [1 << v for v in log]
    out, i, saved = [], 0, 0
    while n3[0] * n3[1] * n3[2] > 1:
        t = tmpl[i]
        i += 1
        if t == 3:
            if i < len(tmpl) and tmpl[i] == 3 and i == len(tmpl) - 1:
                i = saved
            else:
                saved = i
        else:
            out.append("XYZ"[t])
            n3[t] >>= 1
    return "".join(out)


def linear_brick(order, b):
    """idx2::GetLinearBrick: the last character takes the lowest bit of its axis"""
    b = list(b)
    key = 0
    n = len(order)
    for i in range(n - 1, -1, -1):
        d = "XYZ".index(order[i])
        key |= (b[d] & 1) << (n - i - 1)
        b[d] >>= 1
    return key


V12 = {}  # (nb, col) -> the level's v1.2 order string, set by main


def v12_keys(nb, col):
    """per brick (column order: per column, z = 0) its v1.2 index; col drops the z bits"""
    order = V12[(tuple(nb), col)]
    if col:
        order = order.replace("Z", "")
    return order


def brick_order(nb, col, name):
    """the bricks (x, y, z) of a level in stream order"""
    nx, ny, nz = nb
    cells = [(x, y, z) for z in range(nz) for y in range(ny) for x in range(nx)]
    if name == "v12":
        order = v12_keys(nb, col)
        if col:
            return sorted(cells, key=lambda c: (linear_brick(order, (c[0], c[1], 0)), c[2]))
        return sorted(cells, key=lambda c: linear_brick(order, c))
    if name == "raster":
        if col:
            return sorted(cells, key=lambda c: ((c[1] * nx + c[0]), c[2]))
        return cells
    if name == "morton":
        if col:
            return sorted(cells, key=lambda c: ((spread(c[0], 2) | (spread(c[1], 2) << 1)), c[2]))
        return sorted(cells, key=lambda c: spread(c[0], 3) | (spread(c[1], 3) << 1) | (spread(c[2], 3) << 2))
    if name == "hilbert":
        bits = max(1, max(nx, ny, nz - 1 if col else nz).bit_length())
        if col:
            return sorted(cells, key=lambda c: (hilbert_index((c[0], c[1]), bits), c[2]))
        return sorted(cells, key=lambda c: hilbert_index((c[0], c[1], c[2]), bits))
    if name.startswith("tile"):
        t = int(name[4:])
        if col:
            return sorted(cells, key=lambda c: ((c[1] // t) * ((nx + t - 1) // t) + c[0] // t, (c[1] % t) * t + c[0] % t, c[2]))
        tx, ty = (nx + t - 1) // t, (ny + t - 1) // t
        return sorted(cells, key=lambda c: (((c[2] // t) * ty + c[1] // t) * tx + c[0] // t,
                                            ((c[2] % t) * t + c[1] % t) * t + c[0] % t))
    raise ValueError(name)


def load(path):
    with open(path) as f:
        head = f.readline().split()
        nl = int(head[2])
        bd = [int(head[4]), int(head[5]), int(head[6])]
        col = int(head[8]) != 0
        lv = []
        i = 9
        for _ in range(nl):
            lv.append({"D": [int(v) for v in head[i + 1:i + 4]], "NB": [int(v) for v in head[i + 4:i + 7]]})
            i += 7
        units = {}
        for line in f:
            l, x, y, z, sb, nsym, nleaves, tail = (int(v) for v in line.split())
            units.setdefault(l, {}).setdefault((x, y, z), []).append((sb, nsym, nleaves))
    return nl, bd, col, lv, units


def cut_warps(nl, col, lv, units, order):
    """per level: the warps as lists of bricks, with their costs. The encoder's cuts (idx2V7Codec.cpp): per level its
    share of the warps, the brick (column) starts that make the largest warp the smallest (greedy packing under the
    least bound). Order "<name>@<k>": k times the warps; "<name>!eq": the older cuts at equal-cost targets (the first
    brick start past each); "v12a<p>": v1.2's order, equal-cost targets, each cut at the brick start within p% of a
    warp's cost from the target whose v1.2 index has the most trailing zero bits, the nearest on a tie"""
    order, _, eq = order.partition("!")
    eq = eq == "eq"
    order, _, mult = order.partition("@")
    mult = int(mult) if mult else 1
    tol = None
    if order.startswith("v12a"):
        tol = int(order[4:]) / 100.0
        order = "v12"
    seq = []  # (level, brick, cost, cstart)
    tot_sym = tot_c4 = 0
    for l in range(nl):
        for b in brick_order(lv[l]["NB"], col, order):
            for sb, nsym, nleaves in sorted(units[l][b]):
                tot_sym += nsym
                tot_c4 += nleaves // 4
    wsym, wc4 = (tot_c4, tot_sym) if tot_sym < tot_c4 else (1, 1)
    keys = {}  # (level, brick) -> v1.2 index (column order: the column's)
    for l in range(nl):
        if tol is not None:
            ostr = v12_keys(lv[l]["NB"], col)
        for b in brick_order(lv[l]["NB"], col, order):
            if tol is not None:
                keys[(l, b)] = linear_brick(ostr, (b[0], b[1], 0) if col else b)
            us = sorted(units[l][b])
            for i, (sb, nsym, nleaves) in enumerate(us):
                seq.append((l, b, nsym * wsym + (nleaves // 4) * wc4, i == 0 and (not col or b[2] == 0)))
    cost = [0]
    for s in seq:
        cost.append(cost[-1] + s[2])
    sym_per_warp = 32768 // mult
    nwt = max(1, (tot_sym + sym_per_warp - 1) // sym_per_warp)
    warps = []  # (level, [bricks], cost)
    u = 0
    for l in range(nl):
        u0 = u
        while u < len(seq) and seq[u][0] == l:
            u += 1
        u1 = u
        bs = [i for i in range(u0, u1) if seq[i][3]]
        c0, c1 = cost[u0], cost[u1]
        n = int(round(nwt * (c1 - c0) / max(1, cost[-1])))
        n = min(max(n, 1), len(bs))
        starts = [u0]
        bcost = [cost[i] for i in bs]
        if not eq and tol is None:
            ends = [cost[bs[g + 1]] if g + 1 < len(bs) else c1 for g in range(len(bs))]

            def pack(t, cuts=None):
                nw, st = 1, c0
                for g in range(1, len(bs)):
                    if ends[g] - st > t:
                        if cuts is not None:
                            cuts.append(bs[g])
                        st = cost[bs[g]]
                        nw += 1
                return nw
            lo = max(ends[g] - cost[bs[g]] for g in range(len(bs)))
            hi = max(lo, c1 - c0)
            while lo < hi:
                mid = (lo + hi) // 2
                if pack(mid) <= n:
                    hi = mid
                else:
                    lo = mid + 1
            pack(lo, starts)
            n = 0  # (the cuts are made)
        for k in range(1, n):
            tg = c0 + int((c1 - c0) * k / n)
            j = bisect_left(bcost, tg)
            j = min(max(j, 1), len(bs) - 1)
            if tol is not None and len(bs) > 1:
                wc = (c1 - c0) / n
                lo, hi = bisect_left(bcost, tg - tol * wc), bisect_left(bcost, tg + tol * wc + 1)
                best = None
                for jj in range(max(lo, 1), min(hi, len(bs))):
                    kk = keys[(l, seq[bs[jj]][1])]
                    tz = (kk & -kk).bit_length() - 1 if kk else 64
                    sc = (tz, -abs(bcost[jj] - tg))
                    if bs[jj] > starts[-1] and (best is None or sc > best[0]):
                        best = (sc, jj)
                if best is not None:
                    j = best[1]
            if bs[j] > starts[-1]:
                starts.append(bs[j])
        starts.append(u1)
        for a, b in zip(starts, starts[1:]):
            warps.append((l, set(seq[i][1] for i in range(a, b)), cost[b] - cost[a]))
    return warps, cost[-1]


def plan_part(nl, bd, lv, sep, axes, first, last, down, plan="m4"):
    """PlanPart's windows in bricks: per level (lo, hi) brick ranges or None"""
    if plan == "m4":
        return plan_part_m4(nl, bd, lv, sep, axes, first, last, down)
    dims = lv[0]["D"]
    lc = nl - 1
    frm, cnt, strd = [0] * 3, [0] * 3, [0] * 3
    for a in range(3):
        st = 1 << down[a]
        f, l = max(0, first[a]), min(dims[a] - 1, last[a])
        lr = min((l + st - 1) // st * st, (dims[a] - 1) // st * st)
        frm[a], strd[a] = f // st * st, st
        cnt[a] = (lr - frm[a]) // st + 1
    sl = min([down[a] for a in range(3) if axes[a]] or [0])
    sl = min(sl, lc)
    sh = lambda a, L: L if axes[a] else 0
    elo, ehi = {}, {}
    elo[sl], ehi[sl] = [0] * 3, [0] * 3
    for a in range(3):
        ld = lv[sl]["D"][a]
        lf, ls = frm[a] >> sh(a, sl), max(1, strd[a] >> sh(a, sl))
        elo[sl][a], ehi[sl][a] = lf, min(ld - 1, lf + (cnt[a] - 1) * ls)
        if sep[a]:
            elo[sl][a], ehi[sl][a] = 0, ld - 1
    for L in range(sl + 1, lc + 1):
        elo[L], ehi[L] = [0] * 3, [0] * 3
        for a in range(3):
            s = sh(a, 1)
            elo[L][a] = max(0, (elo[L - 1][a] - MARGIN) >> s)
            ehi[L][a] = min(lv[L]["D"][a] - 1, (ehi[L - 1][a] + MARGIN + s) >> s)
    win = {}
    for L in range(sl, lc + 1):
        w = []
        for a in range(3):
            ld = lv[L]["D"][a]
            if L == lc:
                lo, hi = 0, ld - 1
            else:
                blo, bhi = max(0, elo[L][a] - MARGIN) & ~1, min(ld - 1, ehi[L][a] + MARGIN)
                lo, hi = blo // bd[a] * bd[a], min(ld - 1, (bhi // bd[a] + 1) * bd[a] - 1)
            w.append((lo // bd[a], hi // bd[a]))
        win[L] = w
    return win


def plan_part_m4(nl, bd, lv, sep, axes, first, last, down):
    """PlanPart of PR #17 (idx2V7Codec.cpp): the box [Ex's first even - 4, Ex's last rounded up to even + 3], the
    faces' extrapolation (a box from the low face reaches 7, one to the high face starts at (LD - 9) & ~1 at most),
    the coarser Ex = the box's evens but its first, no margin along axes the levels do not lift"""
    dims = lv[0]["D"]
    lc = nl - 1
    frm, cnt, strd = [0] * 3, [0] * 3, [0] * 3
    for a in range(3):
        st = 1 << down[a]
        f, l = max(0, first[a]), min(dims[a] - 1, last[a])
        lr = min((l + st - 1) // st * st, (dims[a] - 1) // st * st)
        frm[a], strd[a] = f // st * st, st
        cnt[a] = (lr - frm[a]) // st + 1
    sl = min([down[a] for a in range(3) if axes[a]] or [0])
    sl = min(sl, lc)
    sh = lambda a, L: L if axes[a] else 0
    elo, ehi = [0] * 3, [0] * 3
    for a in range(3):
        ld = lv[sl]["D"][a]
        lf, ls = frm[a] >> sh(a, sl), max(1, strd[a] >> sh(a, sl))
        elo[a], ehi[a] = lf, min(ld - 1, lf + (cnt[a] - 1) * ls)
        if sep[a]:
            elo[a], ehi[a] = 0, ld - 1
    win = {}
    for L in range(sl, lc + 1):
        w = []
        for a in range(3):
            ld = lv[L]["D"][a]
            if L == lc:
                lo, hi = 0, ld - 1
            else:
                b0, b1 = elo[a], ehi[a]
                if axes[a]:
                    b0 = max(0, (b0 & ~1) - 4)
                    b1 = min(ld - 1, ((b1 + 1) & ~1) + 3)
                    if b0 == 0 and b1 < ld - 1:
                        b1 = min(ld - 1, max(b1, 7))
                    if b1 == ld - 1 and b0 > 0:
                        b0 = max(0, min(b0, (ld - 9) & ~1))
                    lcd = lv[L + 1]["D"][a]
                    ehi[a] = min(lcd - 1, b1 >> 1)
                    elo[a] = min(ehi[a], 0 if b0 == 0 else (b0 >> 1) + 1)
                lo, hi = b0 // bd[a] * bd[a], min(ld - 1, (b1 // bd[a] + 1) * bd[a] - 1)
            w.append((lo // bd[a], hi // bd[a]))
        win[L] = w
    return win


def needed(warps, win):
    n, c = 0, 0
    for l, bricks, cost in warps:
        if l not in win:
            continue
        w = win[l]
        if any(w[0][0] <= b[0] <= w[0][1] and w[1][0] <= b[1] <= w[1][1] and w[2][0] <= b[2] <= w[2][1] for b in bricks):
            n += 1
            c += cost
    return n, c


def main():
    path = sys.argv[1]
    orders = (sys.argv[2] if len(sys.argv) > 2 else "raster,morton,hilbert,tile2,tile4").split(",")
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    plan = sys.argv[4] if len(sys.argv) > 4 else "m4"
    nl, bd, col, lv, units = load(path)
    dims = lv[0]["D"]
    axes = [nl > 1 and lv[1]["D"][a] < lv[0]["D"][a] for a in range(3)]
    sep = [not axes[a] and dims[a] > 1 for a in range(3)]
    for l in range(nl):
        V12[(tuple(lv[l]["NB"]), col)] = v12_order_string(lv[l]["NB"], axes, any(sep))
    parts = []  # (name, [(first, last, down)])
    for s in (32, 64, 128):
        sz = [min(s, dims[a]) for a in range(3)]
        cen = [(dims[a] - sz[a]) // 2 for a in range(3)]
        parts.append(("box%d c" % s, [(cen, [cen[a] + sz[a] - 1 for a in range(3)], [0, 0, 0])]))
        rs = []
        for _ in range(24):
            f = [rng.randrange(0, dims[a] - sz[a] + 1) for a in range(3)]
            rs.append((f, [f[a] + sz[a] - 1 for a in range(3)], [0, 0, 0]))
        parts.append(("box%d r" % s, rs))
    for a, nm in ((0, "x-slice"), (1, "y-slice"), (2, "z-slice")):
        rs = []
        for _ in range(24):
            p = rng.randrange(0, dims[a])
            f, l = [0, 0, 0], [dims[0] - 1, dims[1] - 1, dims[2] - 1]
            f[a] = l[a] = p
            rs.append((f, l, [0, 0, 0]))
        parts.append((nm + " r", rs))
    q = [dims[a] // 4 for a in range(3)]
    e = [3 * dims[a] // 4 - 1 for a in range(3)]
    parts.append(("eighth c", [(q, e, [0, 0, 0])]))
    parts.append(("ds111", [([0, 0, 0], [d - 1 for d in dims], [1, 1, 1])]))
    parts.append(("eighth+ds111", [(q, e, [1, 1, 1])]))
    wins = [(nm, [plan_part(nl, bd, lv, sep, axes, f, l, d, plan) for f, l, d in ps]) for nm, ps in parts]
    res = {}
    nw = {}
    if "ideal" in orders:  # (the floor of any order: warps of one brick each, at the same cost per unit)
        warps, tot = cut_warps(nl, col, lv, units, "raster")
        tot_sym = sum(nsym for l in units for b in units[l] for _, nsym, _ in units[l][b])
        tot_c4 = sum(nlv // 4 for l in units for b in units[l] for _, _, nlv in units[l][b])
        wsym, wc4 = (tot_c4, tot_sym) if tot_sym < tot_c4 else (1, 1)
        one = [(l, {b}, sum(ns * wsym + (nlv // 4) * wc4 for _, ns, nlv in units[l][b])) for l in units for b in units[l]]
        nw["ideal"] = len(one)
        for nm, ws in wins:
            r = [needed(one, w) for w in ws]
            res[("ideal", nm)] = (sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r) / tot)
    for o in orders:
        if o == "ideal":
            continue
        warps, tot = cut_warps(nl, col, lv, units, o)
        nw[o] = len(warps)
        for nm, ws in wins:
            r = [needed(warps, w) for w in ws]
            res[(o, nm)] = (sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r) / tot)
    print("%s (plan %s): %s" % (path, plan, ", ".join("%s %d warps" % (o, nw[o]) for o in orders)))
    print("%-14s" % "part" + "".join("%22s" % o for o in orders))
    for nm, _ in wins:
        print("%-14s" % nm + "".join("%12.1f w %6.1f%%" % (res[(o, nm)][0], 100 * res[(o, nm)][1]) for o in orders))


if __name__ == "__main__":
    main()
