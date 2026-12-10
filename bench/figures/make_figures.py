"""Comparison figures for idx2: both idx2 modes - progressive on (format 1.2) and progressive off (stream v7; v6 in
sessions before it, e.g. master 1d3ca15's) - on the CPU against SPERR / tthresh / SZ3 / MGARD / SZx / the original idx2, and on the GPU against the
cuSZ 0.19 pipelines.
Usage: python -I make_figures.py <dir>   (reads <dir>/data: rd.csv and speed.csv from bench/export_csv.py,
gpu_idx2.jsonl and gpu_cusz.jsonl from bench/gpu/session.sh; writes <dir>/fig/<name>-{light,dark}.png and summary.json;
<dir>/titles.json, optional, replaces the figure titles). bench/repro.sh figures runs it."""
import csv, json, math, os, sys, collections, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, NullFormatter
from matplotlib.lines import Line2D

W = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdlib import curve, bd  # noqa: E402

D = os.path.join(W, "data")
OUT = os.path.join(W, "fig")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- themes (reference palette: 8 slots, both modes)
THEMES = {
  "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                cat=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]),
  "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
               cat=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]),
}
ON, OFF = "idx2 progressive on", "idx2 progressive off"
MODES = [ON, OFF]  # slots 1 (blue) and 2 (orange) in every figure
CPU_CODECS = [ON, OFF, "SPERR", "tthresh", "SZ3", "MGARD", "SZx", "idx2 (original)"]
CPU_MARK = {ON: "o", OFF: "s", "SPERR": "D", "tthresh": "^", "SZ3": "v", "MGARD": "P", "SZx": "X", "idx2 (original)": "*"}
LABEL = {"idx2 (original)": "idx2 v1.0 (original)"}
GON, GOFF = "idx2 GPU progressive on", "idx2 GPU progressive off"
GPU_CODECS = [GON, GOFF, "cuSZ lrz", "cuSZ spl", "cuSZ hicr", "cuSZ hitp"]
GPU_MARK = {GON: "o", GOFF: "s", "cuSZ lrz": "D", "cuSZ spl": "^", "cuSZ hicr": "v", "cuSZ hitp": "P"}
GMODE = {GON: ON, GOFF: OFF}  # (same slot as the CPU mode)
FIELDS = ["miranda/velocityx", "hurricane/TC", "nyx/temperature", "scale/T"]
FNAME = {"miranda/velocityx": "Miranda velocityx (f64, 384×384×256)", "hurricane/TC": "Hurricane TC (f32, 100×500×500)",
         "nyx/temperature": "Nyx temperature (f32, 512³)", "scale/T": "SCALE T (f32, 98×1200×1200)"}


def lab(c):
  return LABEL.get(c, c)


def color(T, c):
  if c in GMODE:
    c = GMODE[c]
  if c in CPU_CODECS:
    return T["cat"][CPU_CODECS.index(c)]
  return T["cat"][GPU_CODECS.index(c)]


def style(T):
  plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
    "figure.facecolor": T["surface"], "axes.facecolor": T["surface"], "savefig.facecolor": T["surface"],
    "text.color": T["ink"], "axes.labelcolor": T["ink2"], "axes.edgecolor": T["axis"], "axes.linewidth": 0.8,
    "xtick.color": T["ink2"], "ytick.color": T["ink2"], "xtick.labelcolor": T["ink2"], "ytick.labelcolor": T["ink2"],
    "grid.color": T["grid"], "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.grid": True, "axes.axisbelow": True,
    "legend.frameon": False, "legend.labelcolor": T["ink"], "axes.titlecolor": T["ink"], "axes.titlelocation": "left",
  })


def clean(ax):
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0, pad=5)


def log2_axis(ax, which, ticks, fmt):
  (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=2)
  a = ax.xaxis if which == "x" else ax.yaxis
  a.set_major_locator(FixedLocator(ticks))
  a.set_major_formatter(FuncFormatter(fmt))
  a.set_minor_locator(NullLocator())
  a.set_minor_formatter(NullFormatter())


def xfmt(v, _=None):
  return f"1/{round(1 / v):d}×" if v < 1 else f"{v:g}×"


def rfmt(v):
  """a ratio for the notes: 2 significant digits below 10, whole numbers above"""
  return f"{v:.2g}" if v < 10 else f"{v:.0f}"


def log2_ticks(vals, max_span=10):
  """powers of 2 covering vals: a tick per factor 2, or per factor 4 on wide ranges (labels must not collide)"""
  e0, e1 = math.floor(math.log2(min(vals))), math.ceil(math.log2(max(vals)))
  step = 1 if e1 - e0 <= max_span else 2
  return [2.0 ** e for e in range(e0 - e0 % step, e1 + step, step)]


def bpvfmt(v, _=None):
  return f"{v:g}"


def head(fig, title, sub, T, y=0.985):
  fig.text(0.012, y, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=T["ink"])
  fig.text(0.012, y - 0.045 * (6.0 / fig.get_figheight()) * (1 + 1.05 * title.count("\n")), sub, ha="left", va="top",
           fontsize=9.5, color=T["ink2"])


def save(fig, name, mode):
  fig.savefig(os.path.join(OUT, f"{name}-{mode}.png"), dpi=170)
  plt.close(fig)


def at(pts, p, k, key="psnr_db"):
  """value k of a codec at PSNR p: log-linear interpolation, no extrapolation (bench/speedcmp.py)"""
  s = sorted(pts, key=lambda r: float(r[key]))
  if not s or p < float(s[0][key]) - 0.5 or p > float(s[-1][key]) + 0.5:
    return None
  if p <= float(s[0][key]):
    return float(s[0][k])
  if p >= float(s[-1][key]):
    return float(s[-1][k])
  for a, b in zip(s, s[1:]):
    xa, xb = float(a[key]), float(b[key])
    if xa <= p <= xb:
      t = (p - xa) / (xb - xa) if xb > xa else 0
      return math.exp(math.log(float(a[k])) + t * (math.log(float(b[k])) - math.log(float(a[k]))))


def med(v):
  return st.median(v) if v else float("nan")


# ---------------------------------------------------------------- CPU data
rd = list(csv.DictReader(open(os.path.join(D, "rd.csv"))))
sp = list(csv.DictReader(open(os.path.join(D, "speed.csv"))))
# the OpenMP setting (wait policy [+ thread binding]) export_csv.py kept for each 16-thread codec (its fastest one)
_pol = os.path.join(D, "speed_policy.json")
POLICY = {k.rsplit(" ", 1)[0]: v["chosen"] for k, v in json.load(open(_pol)).items() if k.endswith(" 16t")} \
  if os.path.exists(_pol) else {}
rd_by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd:
  rd_by[r["field"]][r["codec"]].append(r)

# BD-rate of each codec against each idx2 mode, per field (bench/analyze.py: log2 bpv vs PSNR, 40-140 dB overlap)
bdv = collections.defaultdict(lambda: collections.defaultdict(dict))  # mode -> codec -> field -> %
for f, cs in rd_by.items():
  for m in MODES:
    if m not in cs:
      continue
    ref = curve(cs[m])
    for c, rs in cs.items():
      if c != m:
        v = bd(curve(rs), ref)
        if v is not None:
          bdv[m][c][f] = v

# throughput of each idx2 mode / other codec at each of the mode's timed PSNRs
sp_by = collections.defaultdict(list)
for r in sp:
  sp_by[(r["field"], int(r["threads"]), r["codec"])].append(r)
spd = collections.defaultdict(list)  # (mode, threads, kind, codec) -> ratios
for (f, t, c), mine in list(sp_by.items()):
  if c not in MODES:
    continue
  for oc in CPU_CODECS:
    if oc == c:
      continue
    pts = sp_by.get((f, t, oc), [])
    for r in mine:
      for k, kind in (("encode_mb_s", "Compression"), ("decode_mb_s", "Decompression")):
        v = at(pts, float(r["psnr_db"]), k)
        if v is not None:
          spd[(c, t, kind, oc)].append(float(r[k]) / v)

summary = {"cpu_bd": {m: {lab(c): dict(n=len(v), median=med(list(v.values())), fewer=sum(x > 0 for x in v.values()),
                                       min=min(v.values()), max=max(v.values()), per_field=v)
                          for c, v in bdv[m].items()} for m in MODES},
           "cpu_speed": {f"{m} {t}t {k} vs {lab(c)}": dict(n=len(v), won=sum(x > 1 for x in v), min=min(v), max=max(v),
                                                           median=med(v)) for (m, t, k, c), v in spd.items()},
           "cpu_mbs": {}}
for m in MODES:
  for t in (1, 16):
    mine = [r for r in sp if r["codec"] == m and int(r["threads"]) == t]
    if mine:
      summary["cpu_mbs"][f"{m} {t}t"] = {k: [min(float(r[f"{k}_mb_s"]) for r in mine),
                                             max(float(r[f"{k}_mb_s"]) for r in mine)] for k in ("encode", "decode")}

# ---------------------------------------------------------------- GPU data
# bench/gpu/session.sh times every point in several rounds ("round"): a point keeps its best compression and its
# best decompression over the rounds (each round: a warm-up then the best of 5). The decoded data must not change
# (same PSNR), nor idx2's streams; cuSZ's hicr and hitp streams vary by a few bytes from run to run (< 0.1%; the
# decoded data is the same): their points take the median size of the rounds
rounds = collections.defaultdict(list)  # (field, codec, setting) -> [point of one round]
for l in open(os.path.join(D, "gpu_idx2.jsonl")):
  if not l.startswith("{"):
    continue
  r = json.loads(l)
  if r.get("error"):
    continue
  ds, fld = r["field"].split("-", 1)
  f = f"{ds}/{fld}"
  n = r["raw_bytes"] / (8 if r["f64"] else 4)
  c = GON if r["mode"] == "gpu12" else GOFF
  rounds[(f, c, r["k"])].append(dict(psnr_db=r["psnr"], bits_per_value=8.0 * r["bytes"] / n, bytes=r["bytes"],
                                     enc=r["raw_bytes"] / r["enc_ms"] / 1e6, dec=r["raw_bytes"] / r["dec_ms"] / 1e6,
                                     k=r["k"], range=r["range"]))
for l in open(os.path.join(D, "gpu_cusz.jsonl")):
  if l.startswith("{"):
    r = json.loads(l)
    if "error" in r:
      continue
    c = r["codec"].replace("cuSZ-", "cuSZ ")
    rounds[(r["field"], c, r["rel_eb"])].append(
      dict(psnr_db=r["psnr"], bits_per_value=r["bpv"], bytes=r["bytes"], enc=r["enc_gbs"], dec=r["dec_gbs"],
           eb=r["rel_eb"]))
gpu = collections.defaultdict(list)
gpu_spread = collections.defaultdict(lambda: collections.defaultdict(list))  # codec -> statistic -> per point
for (f, c, _), vs in sorted(rounds.items(), key=lambda kv: str(kv[0])):
  nb = sorted(v["bytes"] for v in vs)
  if len({v["psnr_db"] for v in vs}) > 1 or (nb[0] != nb[-1] and (c in (GON, GOFF) or nb[-1] > 1.001 * nb[0])):
    sys.exit(f"GPU stream changed between rounds: {f} {c} {[(v['bytes'], v['psnr_db']) for v in vs]}")
  mid = sorted(vs, key=lambda v: v["bytes"])[len(vs) // 2]
  best = dict(mid, enc=max(v["enc"] for v in vs), dec=max(v["dec"] for v in vs), rounds=len(vs))
  gpu[(f, c)].append(best)
  if len(vs) > 1:
    t = [sorted((v[k] for v in vs), reverse=True) for k in ("enc", "dec")]  # GB/s, best first
    gpu_spread[c]["second"].append(max(x[0] / x[1] for x in t))
    gpu_spread[c]["slowest"].append(max(x[0] / x[-1] for x in t))
    gpu_spread[c]["bytes"].append(nb[-1] / nb[0] - 1)


def same_tol(f, gm):
  """[(k, GPU bits / CPU bits, GPU PSNR - CPU PSNR)] at the tolerances (range x 2^-k) of both sweeps"""
  out = []
  for r in gpu[(f, gm)]:
    tol = r["range"] * 2.0 ** -r["k"]
    for c in rd_by[f][GMODE[gm]]:
      v = float(c["setting"].split("=")[1])
      if abs(v - tol) <= 1e-5 * tol:  # (rd.csv keeps 6 digits)
        out.append((r["k"], round(r["bits_per_value"] / float(c["bits_per_value"]), 5),
                    round(r["psnr_db"] - float(c["psnr_db"]), 4)))
  return out


summary["gpu_fields"] = {}
for f in FIELDS:
  g = {}
  for gm in (GON, GOFF):
    me = gpu[(f, gm)]
    ref = curve(me)
    g[gm] = dict(n=len(me), psnr=[min(r["psnr_db"] for r in me), max(r["psnr_db"] for r in me)],
                 enc=[min(r["enc"] for r in me), max(r["enc"] for r in me)],
                 dec=[min(r["dec"] for r in me), max(r["dec"] for r in me)],
                 # GPU bits / CPU bits at the tolerances both sweeps have (the two write the same streams; a BD-rate
                 # between them only measures the two tolerance grids' interpolation)
                 gpu_over_cpu_bits_same_tol=same_tol(f, gm),
                 cusz_bd={c: bd(curve(gpu[(f, c)]), ref) for c in GPU_CODECS[2:] if gpu.get((f, c))})
  g["off_vs_on_bd"] = bd(curve(gpu[(f, GOFF)]), curve(gpu[(f, GON)]))
  summary["gpu_fields"][f] = g

# per idx2 GPU point: cuSZ bits (log-interpolated at the same PSNR) / idx2 bits, idx2 GB/s / cuSZ GB/s
gsum = collections.defaultdict(list)  # (gpu mode, kind, cuSZ pipeline) -> ratios
for f in FIELDS:
  for gm in (GON, GOFF):
    for c in GPU_CODECS[2:]:
      pts = gpu.get((f, c))
      if not pts:
        continue
      for r in gpu[(f, gm)]:
        b = at(pts, r["psnr_db"], "bits_per_value")
        if b is None:
          continue
        gsum[(gm, "bits", c)].append(b / r["bits_per_value"])
        gsum[(gm, "enc", c)].append(r["enc"] / at(pts, r["psnr_db"], "enc"))
        gsum[(gm, "dec", c)].append(r["dec"] / at(pts, r["psnr_db"], "dec"))
summary["gpu_points"] = {f"{m} {k} vs {c}": dict(n=len(v), won=sum(x > 1 for x in v), min=min(v), max=max(v),
                                                 median=med(v)) for (m, k, c), v in gsum.items()}
# progressive off vs on, CPU: BD-rate per field
offon = {f: bd(curve(cs[OFF]), curve(cs[ON])) for f, cs in rd_by.items() if ON in cs and OFF in cs}
summary["cpu_off_vs_on_bd"] = dict(median=med([v for v in offon.values() if v is not None]),
                                   per_field=offon)
summary["gpu_rounds"] = {c: dict(rounds=max(r["rounds"] for f in FIELDS for r in gpu.get((f, c), [])),
                                median_second_over_best=med(v["second"]), max_second_over_best=max(v["second"]),
                                median_slowest_over_best=med(v["slowest"]), max_slowest_over_best=max(v["slowest"]),
                                max_bytes_spread=max(v["bytes"]))
                         for c, v in sorted(gpu_spread.items())}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


# ---------------------------------------------------------------- figure pieces
def strip2(ax, rows, T, lane_colors, ticks, note_fn, xlab=""):
  """rows: [(label, {lane: values})]; two lanes per row (lane order = lane_colors' keys), one dot per value, a
  median tick per lane and a note per lane at the right."""
  lanes = list(lane_colors)
  off = {ln: 0.21 - 0.42 * i / max(1, len(lanes) - 1) for i, ln in enumerate(lanes)}
  ax.axvline(1, color=T["axis"], lw=1.2, zorder=1)
  for i, (rl, by) in enumerate(rows):
    y0 = len(rows) - 1 - i
    for ln in lanes:
      vs = sorted(by.get(ln, []))
      if not vs:
        continue
      y = y0 + off[ln]
      jit = [((k * 0.618034) % 1 - 0.5) * 0.15 for k in range(len(vs))]
      ax.scatter(vs, [y + j for j in jit], s=24, color=lane_colors[ln], edgecolors=T["surface"], linewidths=0.9,
                 zorder=3)
      m = st.median(vs)
      ax.plot([m, m], [y - 0.13, y + 0.13], color=T["ink"], lw=1.8, solid_capstyle="round", zorder=4)
      ax.text(1.015, y, note_fn(rl, ln, vs), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6,
              color=T["ink2"])
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([rl for rl, _ in rows][::-1], color=T["ink"], fontsize=10)
  ax.set_ylim(-0.6, len(rows) - 0.4)
  for y in range(len(rows) - 1):
    ax.axhline(y + 0.5, color=T["grid"], lw=0.6, zorder=0)
  log2_axis(ax, "x", ticks, xfmt)
  ax.set_xlim(ticks[0] * 0.85, ticks[-1] * 1.18)
  ax.set_xlabel(xlab)
  ax.grid(axis="y", visible=False)
  clean(ax)
  ax.spines["left"].set_visible(False)


def mode_legend(fig, T, names, y, x=0.012):
  hs = [Line2D([], [], color=color(T, n), marker="o", ms=7, lw=0, mec=T["surface"], label=n) for n in names]
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x, y), ncol=len(hs), fontsize=9.5, handletextpad=0.3,
             columnspacing=1.8)


def tick_word(mode):
  return "Black" if mode == "light" else "White"


def rd_panel(ax, series, T):
  for name, pts, col, mk, lw, ls, z, *ms in series:
    pts = sorted(pts, key=lambda r: float(r["bits_per_value"]))
    ax.plot([float(r["bits_per_value"]) for r in pts], [float(r["psnr_db"]) for r in pts], color=col, lw=lw, ls=ls,
            marker=mk, ms=(ms[0] if ms else 5.5) if mk else 0, mec=T["surface"], mew=0.9, zorder=z, label=name)
  ax.set_xscale("log", base=10)
  ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
  ax.xaxis.set_major_formatter(FuncFormatter(bpvfmt))
  ax.xaxis.set_minor_locator(NullLocator())
  ax.set_xlabel("bits per value (log scale)")
  ax.set_ylabel("PSNR (dB)")
  clean(ax)


# the two idx2 modes often coincide: on = thick line, large circles (below); off = thin line, small squares (on top)
MODE_LINE = {0: dict(lw=3.2, ms=7.0, z=5), 1: dict(lw=1.5, ms=4.6, z=6)}


def mode_line(i):
  d = MODE_LINE[i]
  return d["lw"], d["z"], d["ms"]


# ---------------------------------------------------------------- CPU figures
def fig_cpu_bits(mode):
  T = THEMES[mode]
  style(T)
  others = [c for c in CPU_CODECS[2:] if bdv[ON].get(c)]
  order = sorted(others, key=lambda c: med(list(bdv[ON][c].values())))
  rows = [(lab(c), {m: [1 + v / 100 for v in bdv[m][c].values()] for m in MODES}) for c in order]
  fig, ax = plt.subplots(figsize=(10.5, 5.6))
  fig.subplots_adjust(left=0.15, right=0.72, top=0.78, bottom=0.12)
  strip2(ax, rows, T, {m: color(T, m) for m in MODES}, [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64],
         lambda c, m, v: f"{st.median(v):.2f}×  ·  idx2 smaller on {sum(x > 1 for x in v)}/{len(v)}",
         "Bits the other codec needs for the same PSNR ÷ bits idx2 needs (log scale; one dot per field)")
  ax.text(1.06, 1.02, "other codec needs more bits →", transform=ax.get_xaxis_transform(), fontsize=8.5,
          color=T["ink2"], ha="left")
  ax.text(0.94, 1.02, "← fewer", transform=ax.get_xaxis_transform(), fontsize=8.5, color=T["ink2"], ha="right")
  mode_legend(fig, T, MODES, 0.875)
  head(fig, TITLE_BITS,
       f"BD-rate on {len(offon)} SDRBench fields (Miranda, Hurricane, Nyx, SCALE, QMCPack), PSNR 40–140 dB where the curves "
       f"overlap.\n{tick_word(mode)} tick = median; notes: median · fields where idx2 is smaller.", T)
  save(fig, "cpu_bits", mode)


def fig_cpu_speed(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(13.2, 7.6))
  fig.subplots_adjust(left=0.105, right=0.87, top=0.79, bottom=0.08, hspace=0.42, wspace=0.92)
  panels = {}
  for t in (1, 16):
    for kind in ("Compression", "Decompression"):
      cs = [c for c in ["SZx", "SZ3", "SPERR", "idx2 (original)", "MGARD", "tthresh"]
            if any(spd.get((m, t, kind, c)) for m in MODES)]
      panels[(t, kind)] = [(lab(c), {m: spd.get((m, t, kind, c), []) for m in MODES}) for c in cs]
  ticks = log2_ticks([1] + [x for rows in panels.values() for _, by in rows for v in by.values() for x in v], 7)
  for i, t in enumerate((1, 16)):
    for j, kind in enumerate(("Compression", "Decompression")):
      ax = axs[i][j]
      rows = panels[(t, kind)]
      strip2(ax, rows, T, {m: color(T, m) for m in MODES}, ticks,
             lambda c, m, v: f"{rfmt(st.median(v))}× · faster at {sum(x > 1 for x in v)}/{len(v)}")
      ax.set_title(f"{kind}, {t} thread{'s' if t > 1 else ''}", pad=8)
  fig.text(0.5, 0.012, "idx2 throughput ÷ other codec's throughput at the same PSNR (log scale; right of 1× = idx2 "
           "faster)", ha="center", fontsize=9.5, color=T["ink2"])
  mode_legend(fig, T, MODES, 0.875)
  head(fig, TITLE_SPEED,
       "One dot per idx2 timing point (4 fields × 4 tolerances); the other codec's MB/s interpolated at the same PSNR, "
       f"no extrapolation. {tick_word(mode)} tick = median.\n"
       "Every codec timed alike, in memory: library calls only (no file I/O, no process start), warm-up then best of 3; "
       "Threadripper PRO 3975WX. 16 threads: best of 3 rounds, each codec\nunder its fastest OpenMP setting (wait policy, thread binding)"
       + (" (" + ", ".join(f"{c}: {p}" for c, p in POLICY.items()) + ")" if POLICY else "")
       + ". SZ3, MGARD, idx2 v1.0: one thread only.", T)
  save(fig, "cpu_speed", mode)


def fig_cpu_rd(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(11, 8.4))
  fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.07, hspace=0.32, wspace=0.14)
  for ax, f in zip(axs.flat, FIELDS):
    ser = []
    for c in CPU_CODECS[::-1]:
      rs = [r for r in rd_by[f].get(c, []) if 40 <= float(r["psnr_db"]) <= 150 and float(r["bits_per_value"]) <= 24]
      if rs:
        if c in MODES:
          lw, z, ms = mode_line(MODES.index(c))
          ser.append((lab(c), rs, color(T, c), CPU_MARK[c], lw, "-", z, ms))
        else:
          ser.append((lab(c), rs, color(T, c), CPU_MARK[c], 1.3, "-", 3))
    rd_panel(ax, ser, T)
    ax.set_title(FNAME[f], pad=6)
  hs = [Line2D([], [], color=color(T, c), marker=CPU_MARK[c], ms=mode_line(MODES.index(c))[2] if c in MODES else 6,
               lw=mode_line(MODES.index(c))[0] if c in MODES else 1.3, mec=T["surface"], label=lab(c))
        for c in CPU_CODECS]
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.012, 0.905), ncol=4, fontsize=9.5, handlelength=2.2,
             columnspacing=1.6)
  head(fig, TITLE_RD,
       "PSNR against bits per value on the four fields that were also timed. Each point is one setting (idx2 tolerance, "
       "SZ3/SZx/MGARD error bound, SPERR/tthresh target PSNR).", T, y=0.985)
  save(fig, "cpu_rd", mode)


# ---------------------------------------------------------------- GPU figures
def ntol():
  n = sorted({len(gpu[(f, m)]) for f in FIELDS for m in (GON, GOFF)})
  return f"{n[0]}" if n[0] == n[-1] else f"{n[0]}–{n[-1]}"


def gpu_handles(T, cpu_refs=False):
  hs = [Line2D([], [], color=color(T, c), marker=GPU_MARK[c], ms=mode_line(GPU_CODECS.index(c))[2] if c in GMODE else 6,
               lw=mode_line(GPU_CODECS.index(c))[0] if c in GMODE else 1.3, mec=T["surface"], label=c)
        for c in GPU_CODECS]
  if cpu_refs:
    hs += [Line2D([], [], color=color(T, m), lw=1.3, ls=(0, (4, 3)), label=f"{m} (CPU)") for m in MODES]
  return hs


def fig_gpu_summary(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(3, 1, figsize=(11, 10.4))
  fig.subplots_adjust(left=0.12, right=0.76, top=0.80, bottom=0.085, hspace=0.55)
  ticks = log2_ticks([1] + [x for v in gsum.values() for x in v])
  for ax, (k, ttl, note) in zip(axs, (("bits", "Bits cuSZ needs ÷ bits idx2 needs", "smaller"),
                                      ("enc", "idx2 compression GB/s ÷ cuSZ's", "faster"),
                                      ("dec", "idx2 decompression GB/s ÷ cuSZ's", "faster"))):
    rows = [(c, {gm: gsum.get((gm, k, c), []) for gm in (GON, GOFF)}) for c in GPU_CODECS[2:]
            if any(gsum.get((gm, k, c)) for gm in (GON, GOFF))]
    strip2(ax, rows, T, {gm: color(T, gm) for gm in (GON, GOFF)}, ticks,
           lambda c, m, v, note=note: f"{rfmt(st.median(v))}× · {note} at {sum(x > 1 for x in v)}/{len(v)}")
    ax.set_title(ttl, pad=8)
  fig.text(0.012, 0.016, f"At each idx2 GPU point (4 fields × {ntol()} tolerances), the cuSZ pipeline interpolated "
           "at the same PSNR, no extrapolation.\nLog scale; right of 1× = idx2 better. "
           f"{tick_word(mode)} tick = median.", ha="left", fontsize=9.5, color=T["ink2"])
  mode_legend(fig, T, [GON, GOFF], 0.885)
  head(fig, TITLE_GSUM,
       "cuSZ 0.19 pipelines lrz (default), spl, hicr, hitp; RTX 6000 Ada, input and output on the device, all timed in one "
       "session, best of 3 rounds.\nMiranda (f64) has lrz only: the other pipelines do not accept f64 input.", T)
  save(fig, "gpu_summary", mode)


def fig_gpu_rd(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(11, 8.4))
  fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.07, hspace=0.32, wspace=0.14)
  for ax, f in zip(axs.flat, FIELDS):
    ser = []
    lo = min(r["psnr_db"] for gm in (GON, GOFF) for r in gpu[(f, gm)]) - 3
    hi = max(r["psnr_db"] for gm in (GON, GOFF) for r in gpu[(f, gm)]) + 3
    for m in MODES:
      ref = [r for r in rd_by[f][m] if lo <= float(r["psnr_db"]) <= hi]
      ser.append((f"{m} (CPU)", ref, color(T, m), None, 1.3, (0, (4, 3)), 6))
    for c in GPU_CODECS[::-1]:
      pts = [r for r in gpu.get((f, c), []) if r["bits_per_value"] <= 24]
      if pts:
        if c in GMODE:
          lw, z, ms = mode_line(GPU_CODECS.index(c))
          ser.append((c, pts, color(T, c), GPU_MARK[c], lw, "-", z, ms))
        else:
          ser.append((c, pts, color(T, c), GPU_MARK[c], 1.3, "-", 3))
    rd_panel(ax, ser, T)
    if f == "miranda/velocityx":
      ax.text(0.02, 0.04, "cuSZ spl / hicr / hitp do not accept f64", transform=ax.transAxes, ha="left", fontsize=8.5,
              color=T["ink2"])
    ax.set_title(FNAME[f], pad=6)
  fig.legend(handles=gpu_handles(T, True), loc="upper left", bbox_to_anchor=(0.012, 0.905), ncol=4, fontsize=9.5,
             handlelength=2.4, columnspacing=1.6)
  head(fig, TITLE_GRD, f"idx2 GPU at {ntol()} tolerances (2⁻⁶ … 2⁻²⁰ of the range); cuSZ 0.19 pipelines at relative "
       "error bounds 10⁻² … 10⁻⁶. Dashed: the CPU's idx2 in the same mode.", T, y=0.985)
  save(fig, "gpu_rd", mode)


def fig_gpu_speed(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 4, figsize=(13, 6.9), sharey="row")
  fig.subplots_adjust(left=0.06, right=0.99, top=0.77, bottom=0.09, hspace=0.42, wspace=0.10)
  top = max(max(r[k] for r in v) for v in gpu.values() for k in ("enc", "dec"))
  ymax = 100 * math.ceil(top / 100 + 0.2)
  for j, f in enumerate(FIELDS):
    for i, (k, kind) in enumerate((("enc", "Compression"), ("dec", "Decompression"))):
      ax = axs[i][j]
      for c in GPU_CODECS[::-1]:
        pts = sorted(gpu.get((f, c), []), key=lambda r: r["psnr_db"])
        if not pts:
          continue
        lw, z, ms = mode_line(GPU_CODECS.index(c)) if c in GMODE else (1.3, 3, 5.5)
        ax.plot([r["psnr_db"] for r in pts], [r[k] for r in pts], color=color(T, c), marker=GPU_MARK[c], ms=ms,
                mec=T["surface"], mew=0.9, lw=lw, zorder=z)
      ax.set_ylim(0, ymax)
      ax.set_yticks(range(0, ymax, 100))
      clean(ax)
      if i == 0:
        ax.set_title(FNAME[f].split(" (")[0], pad=6)
      if j == 0:
        ax.set_ylabel(f"{kind}\nGB/s")
      if i == 1:
        ax.set_xlabel("PSNR (dB)")
  fig.legend(handles=gpu_handles(T), loc="upper left", bbox_to_anchor=(0.008, 0.885), ncol=6, fontsize=9.5,
             handlelength=2.2, columnspacing=1.4)
  head(fig, TITLE_GSPEED, "Input and output on the device, no host transfers, best of 5 after a warm-up; RTX 6000 Ada; "
       "idx2 and cuSZ timed in one session, best of 3 rounds.\nidx2 progressive on writes its files from the host (16 threads): that work "
       "is included.", T, y=0.985)
  save(fig, "gpu_speed", mode)


TITLE_BITS = "CPU: both idx2 modes need fewer bits than every other codec on most fields"
TITLE_SPEED = "CPU throughput at equal PSNR, both idx2 modes"
TITLE_RD = "CPU rate-distortion: up and to the left is better"
TITLE_GSUM = "GPU at equal PSNR: both idx2 modes against the cuSZ pipelines"
TITLE_GRD = "GPU rate-distortion: up and to the left is better"
TITLE_GSPEED = "GPU throughput against quality"
if os.path.exists(os.path.join(W, "titles.json")):  # (the titles state the findings: written once the data are in)
  globals().update(json.load(open(os.path.join(W, "titles.json"), encoding="utf-8")))
for m in ("light", "dark"):
  fig_cpu_bits(m)
  if spd:
    fig_cpu_speed(m)
  fig_cpu_rd(m)
  fig_gpu_summary(m)
  fig_gpu_rd(m)
  fig_gpu_speed(m)
print("ok")
