"""Static figures for the idx2 v1.2 PR: CPU idx2 v1.2 vs SPERR / tthresh / SZ3 / MGARD / SZx / idx2 v1.0 (the original).
Usage: python -I make_figures.py .   (reads ./data, writes ./fig/<name>-{light,dark}.png and fig/summary.json)"""
import csv, json, math, os, sys, collections, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, NullFormatter
from matplotlib.lines import Line2D

W = sys.argv[1]
sys.path.insert(0, W)
from rdlib import curve, bd  # noqa: E402

D = os.path.join(W, "data")
OUT = os.path.join(W, "fig")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- themes (reference palette, both modes validated)
THEMES = {
  "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                cat=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]),
  "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
               cat=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"]),
}
MAIN = "idx2 v1.2"
# codec names in rd.csv / speed.csv, in fixed slot order (slot 7 = the original idx2, as in the earlier figures)
CPU_CODECS = [MAIN, "SPERR", "tthresh", "SZ3", "MGARD", "SZx", "idx2 (original)"]
LABEL = {"idx2 (original)": "idx2 v1.0"}
CPU_MARK = {MAIN: "o", "SPERR": "s", "tthresh": "^", "SZ3": "D", "MGARD": "v", "SZx": "P", "idx2 (original)": "X"}
FIELDS = ["miranda/velocityx", "hurricane/TC", "nyx/temperature", "scale/T"]
FNAME = {"miranda/velocityx": "Miranda velocityx (f64, 384×384×256)", "hurricane/TC": "Hurricane TC (f32, 100×500×500)",
         "nyx/temperature": "Nyx temperature (f32, 512³)", "scale/T": "SCALE T (f32, 98×1200×1200)"}


def lab(c):
  return LABEL.get(c, c)


def cpu_color(T, c):
  return T["cat"][CPU_CODECS.index(c)]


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
  return f"{v:g}×"


def bpvfmt(v, _=None):
  return f"{v:g}"


def head(fig, title, sub, T, y=0.985):
  fig.text(0.012, y, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=T["ink"])
  fig.text(0.012, y - 0.045 * (6.0 / fig.get_figheight()) * (1 + 1.05 * title.count("\n")), sub, ha="left", va="top",
           fontsize=9.5, color=T["ink2"])


def save(fig, name, mode):
  fig.savefig(os.path.join(OUT, f"{name}-{mode}.png"), dpi=170)
  plt.close(fig)


# ---------------------------------------------------------------- data
rd = list(csv.DictReader(open(os.path.join(D, "rd.csv"))))
sp = list(csv.DictReader(open(os.path.join(D, "speed.csv"))))
rd_by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd:
  rd_by[r["field"]][r["codec"]].append(r)

# BD-rate of each codec against idx2 v1.2, per field (as bench/analyze.py: log2 bpv vs PSNR, 40-140 dB overlap)
bdv = collections.defaultdict(dict)
for f, cs in rd_by.items():
  if MAIN not in cs:
    continue
  ref = curve(cs[MAIN])
  for c, rs in cs.items():
    if c != MAIN:
      v = bd(curve(rs), ref)
      if v is not None:
        bdv[c][f] = v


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


# throughput of idx2 v1.2 / other codec at each idx2 v1.2 timed PSNR
sp_by = collections.defaultdict(list)
for r in sp:
  sp_by[(r["field"], int(r["threads"]), r["codec"])].append(r)
spd = collections.defaultdict(list)  # (threads, kind, codec) -> ratios
for (f, t, c), mine in list(sp_by.items()):
  if c != MAIN:
    continue
  for oc in CPU_CODECS[1:]:
    pts = sp_by.get((f, t, oc), [])
    for r in mine:
      for k, kind in (("encode_mb_s", "Compression"), ("decode_mb_s", "Decompression")):
        v = at(pts, float(r["psnr_db"]), k)
        if v is not None:
          spd[(t, kind, oc)].append(float(r[k]) / v)

summary = {"bd": {lab(c): dict(n=len(v), median=st.median(v.values()), mean=st.mean(v.values()),
                               fewer=sum(x > 0 for x in v.values()), min=min(v.values()), max=max(v.values()),
                               per_field=v)
                  for c, v in bdv.items()},
           "speed": {f"{t}t {k} {lab(c)}": dict(n=len(v), won=sum(x > 1 for x in v), min=min(v), max=max(v),
                                                median=st.median(v)) for (t, k, c), v in spd.items()},
           "main_mbs": {}}
for t in (1, 16):
  mine = [r for r in sp if r["codec"] == MAIN and int(r["threads"]) == t]
  if mine:
    summary["main_mbs"][f"{t}t"] = {k: [min(float(r[f"{k}_mb_s"]) for r in mine), max(float(r[f"{k}_mb_s"]) for r in mine)]
                                    for k in ("encode", "decode")}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


# ---------------------------------------------------------------- figures
def strip(ax, rows, T, colors, xlab, ticks, note_fn):
  """rows: [(codec, values)], one dot per value, a median tick, a note at the right."""
  ax.axvline(1, color=T["axis"], lw=1.2, zorder=1)
  for i, (c, vals) in enumerate(rows):
    y = len(rows) - 1 - i
    vs = sorted(vals)
    jit = [((k * 0.618034) % 1 - 0.5) * 0.36 for k in range(len(vs))]
    ax.scatter(vs, [y + j for j in jit], s=30, color=colors[c], edgecolors=T["surface"], linewidths=1.0, zorder=3)
    m = st.median(vs)
    ax.plot([m, m], [y - 0.32, y + 0.32], color=T["ink"], lw=2.0, solid_capstyle="round", zorder=4)
    ax.text(1.015, y, note_fn(c, vals), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
            color=T["ink2"])
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([lab(c) for c, _ in rows][::-1], color=T["ink"], fontsize=10)
  ax.set_ylim(-0.6, len(rows) - 0.4)
  log2_axis(ax, "x", ticks, xfmt)
  ax.set_xlim(ticks[0] * 0.85, ticks[-1] * 1.18)
  ax.set_xlabel(xlab)
  ax.grid(axis="y", visible=False)
  clean(ax)
  ax.spines["left"].set_visible(False)


def tick_word(mode):
  return "Black" if mode == "light" else "White"


def fig_cpu_bits(mode):
  T = THEMES[mode]
  style(T)
  order = sorted((c for c in CPU_CODECS[1:] if c in bdv), key=lambda c: st.median(bdv[c].values()))
  rows = [(c, [1 + v / 100 for v in bdv[c].values()]) for c in order]
  fig, ax = plt.subplots(figsize=(10, 4.6))
  fig.subplots_adjust(left=0.13, right=0.70, top=0.80, bottom=0.14)
  colors = {c: cpu_color(T, c) for c in CPU_CODECS}
  strip(ax, rows, T, colors, f"Bits needed for the same PSNR, relative to {MAIN} (log scale; one dot per field)",
        [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64],
        lambda c, v: f"median {st.median(v):.2f}×  ·  {MAIN} smaller on {sum(x > 1 for x in v)}/{len(v)} fields")
  ax.text(1.06, 1.02, "other codec needs more bits →", transform=ax.get_xaxis_transform(), fontsize=8.5,
          color=T["ink2"], ha="left")
  ax.text(0.94, 1.02, "← fewer", transform=ax.get_xaxis_transform(), fontsize=8.5, color=T["ink2"], ha="right")
  head(fig, TITLE_BITS,
       "BD-rate on 31 SDRBench fields (Miranda, Hurricane, Nyx, SCALE, QMCPack), PSNR 40–140 dB where the curves overlap. "
       f"{tick_word(mode)} tick = median.", T)
  save(fig, "cpu_bits", mode)


def fig_cpu_speed(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
  fig.subplots_adjust(left=0.10, right=0.86, top=0.80, bottom=0.09, hspace=0.55, wspace=0.70)
  colors = {c: cpu_color(T, c) for c in CPU_CODECS}
  ticks = [0.5, 1, 2, 4, 8, 16, 32, 64, 128]
  for i, t in enumerate((1, 16)):
    for j, kind in enumerate(("Compression", "Decompression")):
      ax = axs[i][j]
      cs = [c for c in ["SZx", "SZ3", "SPERR", "idx2 (original)", "MGARD", "tthresh"] if spd.get((t, kind, c))]
      rows = [(c, spd[(t, kind, c)]) for c in cs]
      strip(ax, rows, T, colors, "", ticks, lambda c, v: f"faster at {sum(x > 1 for x in v)}/{len(v)}")
      ax.set_title(f"{kind}, {t} thread{'s' if t > 1 else ''}", pad=8)
  fig.text(0.5, 0.012, f"{MAIN} throughput ÷ other codec's throughput at the same PSNR "
           f"(log scale; right of 1× = {MAIN} faster)", ha="center", fontsize=9.5, color=T["ink2"])
  head(fig, TITLE_SPEED,
       f"One dot per {MAIN} timing point (4 fields × 4 tolerances); the other codec's MB/s interpolated at the same PSNR, "
       f"no extrapolation. {tick_word(mode)} tick = median.\n"
       "Whole command incl. I/O, page-cached input, Threadripper PRO 3975WX, all codecs timed in one session. "
       "SZ3, MGARD and idx2 v1.0 were timed with one thread only.", T)
  save(fig, "cpu_speed", mode)


def rd_panel(ax, series, T, xlab=True, ylab=True):
  for name, pts, color, mk, lw, ls, z in series:
    pts = sorted(pts, key=lambda r: float(r["bits_per_value"]))
    xs = [float(r["bits_per_value"]) for r in pts]
    ys = [float(r["psnr_db"]) for r in pts]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, marker=mk, ms=5.5 if mk else 0, mec=T["surface"], mew=0.9, zorder=z,
            label=name)
  ax.set_xscale("log", base=10)
  ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
  ax.xaxis.set_major_formatter(FuncFormatter(bpvfmt))
  ax.xaxis.set_minor_locator(NullLocator())
  if xlab:
    ax.set_xlabel("bits per value (log scale)")
  if ylab:
    ax.set_ylabel("PSNR (dB)")
  clean(ax)


def fig_cpu_rd(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
  fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.07, hspace=0.32, wspace=0.14)
  for ax, f in zip(axs.flat, FIELDS):
    ser = []
    for c in CPU_CODECS[::-1]:
      rs = [r for r in rd_by[f].get(c, []) if 40 <= float(r["psnr_db"]) <= 150 and float(r["bits_per_value"]) <= 24]
      if rs:
        main = c == MAIN
        ser.append((lab(c), rs, cpu_color(T, c), CPU_MARK[c], 2.4 if main else 1.4, "-", 5 if main else 3))
    rd_panel(ax, ser, T)
    ax.set_title(FNAME[f], pad=6)
  hs = [Line2D([], [], color=cpu_color(T, c), marker=CPU_MARK[c], ms=6, lw=2.4 if c == MAIN else 1.4,
               mec=T["surface"], label=lab(c)) for c in CPU_CODECS]
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.012, 0.915), ncol=7, fontsize=9.5, handlelength=2.2,
             columnspacing=1.6)
  head(fig, "CPU rate-distortion: up and to the left is better",
       "PSNR against bits per value on the four fields that were also timed. "
       "Each point is one setting (idx2 tolerance, SZ3/SZx/MGARD error bound, SPERR/tthresh target PSNR).", T, y=0.985)
  save(fig, "cpu_rd", mode)


TITLE_BITS = "CPU: idx2 v1.2 needs fewer bits than every other codec on most fields"
TITLE_SPEED = "CPU: at equal PSNR idx2 v1.2 is faster than every other codec; only single-thread SZx is close"
for m in ("light", "dark"):
  fig_cpu_bits(m)
  if spd:
    fig_cpu_speed(m)
  fig_cpu_rd(m)
print("ok")
