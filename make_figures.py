"""GPU figures for the gpu-enc3 PR: idx2 GPU against the cuSZ 0.19 pipelines (and the CPU idx2 v1.2 as a reference).
Usage: python -I make_figures.py <dir>   (reads <dir>/data, writes <dir>/fig/<name>-{light,dark}.png and summary.json)"""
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
                cat=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"], ref="#6aabf1"),
  "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
               cat=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"], ref="#84b9f3"),
}
GPU_CODECS = ["idx2 GPU", "cuSZ lrz", "cuSZ spl", "cuSZ hicr", "cuSZ hitp"]  # slots 1..5, as in the PR #1 figures
GPU_MARK = {"idx2 GPU": "o", "cuSZ lrz": "s", "cuSZ spl": "^", "cuSZ hicr": "D", "cuSZ hitp": "v"}
CPU_REF = "idx2 v1.2"  # the CPU codec's default format on master, drawn dashed on the GPU RD panels
FIELDS = ["miranda/velocityx", "hurricane/TC", "nyx/temperature", "scale/T"]
FNAME = {"miranda/velocityx": "Miranda velocityx (f64, 384×384×256)", "hurricane/TC": "Hurricane TC (f32, 100×500×500)",
         "nyx/temperature": "Nyx temperature (f32, 512³)", "scale/T": "SCALE T (f32, 98×1200×1200)"}

TITLE_SUMMARY = ("GPU at equal PSNR: idx2 is smaller than every cuSZ pipeline at every point; it compresses\n"
                 "faster than hicr (cuSZ's best ratio) everywhere and than spl at most points")
TITLE_RD = "GPU rate-distortion: cuSZ needs 2.3–17× more bits than idx2 GPU; the CPU's v1.2 format needs 5–6% fewer"
TITLE_SPEED = "GPU throughput against quality: idx2 is faster than cuSZ hicr everywhere and than spl at most points"


def gpu_color(T, c):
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


# ---------------------------------------------------------------- data
cpu = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(os.path.join(D, "cpu_rd.csv"))):
  cpu[r["field"]][r["codec"]].append(r)

gpu = collections.defaultdict(list)
for fn in ("gpu_idx2.jsonl", "gpu_cusz.jsonl"):
  for l in open(os.path.join(D, fn)):
    if l.startswith("{"):
      r = json.loads(l)
      if "error" in r:
        continue
      c = "idx2 GPU" if r["codec"] == "idx2-gpu" else r["codec"].replace("cuSZ-", "cuSZ ")
      gpu[(r["field"], c)].append(dict(psnr_db=r["psnr"], bits_per_value=r["bpv"], enc=r["enc_gbs"], dec=r["dec_gbs"],
                                       eb=r["rel_eb"]))

summary = {"fields": {}}
for f in FIELDS:
  me = gpu[(f, "idx2 GPU")]
  ref = curve(me)
  g = {"cpu_bd_vs_gpu": {c: bd(curve(cpu[f][c]), ref) for c in cpu[f]},
       "idx2": dict(n=len(me), psnr=[min(r["psnr_db"] for r in me), max(r["psnr_db"] for r in me)],
                    enc=[min(r["enc"] for r in me), max(r["enc"] for r in me)],
                    dec=[min(r["dec"] for r in me), max(r["dec"] for r in me)])}
  for c in GPU_CODECS[1:]:
    pts = gpu.get((f, c))
    if pts:
      g[c] = dict(bd=bd(curve(pts), ref), enc_abs=[min(r["enc"] for r in pts), max(r["enc"] for r in pts)],
                  dec_abs=[min(r["dec"] for r in pts), max(r["dec"] for r in pts)])
  summary["fields"][f] = g

# per idx2 GPU point: cuSZ bits (log-interpolated at the same PSNR) / idx2 bits, idx2 GB/s / cuSZ GB/s
gsum = collections.defaultdict(list)
for f in FIELDS:
  me = gpu[(f, "idx2 GPU")]
  for c in GPU_CODECS[1:]:
    pts = gpu.get((f, c))
    if not pts:
      continue
    for r in me:
      b = at(pts, r["psnr_db"], "bits_per_value")
      if b is None:
        continue
      gsum[("bits", c)].append(b / r["bits_per_value"])
      gsum[("enc", c)].append(r["enc"] / at(pts, r["psnr_db"], "enc"))
      gsum[("dec", c)].append(r["dec"] / at(pts, r["psnr_db"], "dec"))
summary["points"] = {f"{k} {c}": dict(n=len(v), won=sum(x > 1 for x in v), min=min(v), max=max(v), median=st.median(v))
                     for (k, c), v in gsum.items()}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


# ---------------------------------------------------------------- figures
def strip(ax, rows, T, colors, xlab, ticks, note_fn):
  """rows: [(label, values)], one dot per value, a median tick, a note at the right."""
  ax.axvline(1, color=T["axis"], lw=1.2, zorder=1)
  for i, (lab, vals) in enumerate(rows):
    y = len(rows) - 1 - i
    vs = sorted(vals)
    jit = [((k * 0.618034) % 1 - 0.5) * 0.36 for k in range(len(vs))]
    ax.scatter(vs, [y + j for j in jit], s=30, color=colors[lab], edgecolors=T["surface"], linewidths=1.0, zorder=3)
    m = st.median(vs)
    ax.plot([m, m], [y - 0.32, y + 0.32], color=T["ink"], lw=2.0, solid_capstyle="round", zorder=4)
    ax.text(1.015, y, note_fn(lab, vals), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9,
            color=T["ink2"])
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([lab for lab, _ in rows][::-1], color=T["ink"], fontsize=10)
  ax.set_ylim(-0.6, len(rows) - 0.4)
  log2_axis(ax, "x", ticks, xfmt)
  ax.set_xlim(ticks[0] * 0.85, ticks[-1] * 1.18)
  ax.set_xlabel(xlab)
  ax.grid(axis="y", visible=False)
  clean(ax)
  ax.spines["left"].set_visible(False)


def rd_panel(ax, series, T):
  for lab, pts, color, mk, lw, ls, z in series:
    pts = sorted(pts, key=lambda r: float(r["bits_per_value"]))
    ax.plot([float(r["bits_per_value"]) for r in pts], [float(r["psnr_db"]) for r in pts], color=color, lw=lw, ls=ls,
            marker=mk, ms=5.5 if mk else 0, mec=T["surface"], mew=0.9, zorder=z, label=lab)
  ax.set_xscale("log", base=10)
  ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
  ax.xaxis.set_major_formatter(FuncFormatter(bpvfmt))
  ax.xaxis.set_minor_locator(NullLocator())
  ax.set_xlabel("bits per value (log scale)")
  ax.set_ylabel("PSNR (dB)")
  clean(ax)


def ntol():
  n = sorted({len(gpu[(f, "idx2 GPU")]) for f in FIELDS})
  return f"{n[0]}" if n[0] == n[-1] else f"{n[0]}–{n[-1]}"


def legend_handles(T):
  return [Line2D([], [], color=gpu_color(T, c), marker=GPU_MARK[c], ms=6, lw=2.4 if c == "idx2 GPU" else 1.4,
                 mec=T["surface"], label=c) for c in GPU_CODECS]


def fig_gpu_summary(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(3, 1, figsize=(10.5, 9.0))
  fig.subplots_adjust(left=0.12, right=0.80, top=0.835, bottom=0.095, hspace=0.62)
  colors = {c: gpu_color(T, c) for c in GPU_CODECS}
  ticks = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]
  for ax, (k, ttl, note) in zip(axs, (("bits", "Bits cuSZ needs ÷ bits idx2 needs", "smaller"),
                                      ("enc", "idx2 compression GB/s ÷ cuSZ's", "faster"),
                                      ("dec", "idx2 decompression GB/s ÷ cuSZ's", "faster"))):
    rows = [(c, gsum[(k, c)]) for c in GPU_CODECS[1:] if gsum.get((k, c))]
    strip(ax, rows, T, colors, "", ticks, lambda c, v, note=note: f"{note} at {sum(x > 1 for x in v)}/{len(v)}")
    ax.set_title(ttl, pad=8)
  fig.text(0.012, 0.018, f"At each idx2 GPU point (4 fields × {ntol()} tolerances), the cuSZ pipeline "
           "interpolated at the same PSNR, no extrapolation.\nLog scale; right of 1× = idx2 better. "
           f"{'Black' if mode == 'light' else 'White'} tick = median.", ha="left", fontsize=9.5, color=T["ink2"])
  head(fig, TITLE_SUMMARY,
       "cuSZ 0.19 pipelines lrz (default), spl, hicr, hitp; RTX 6000 Ada, data on the device, all timed in one session.\n"
       "Miranda (f64) has lrz only: the other pipelines do not accept f64 input.", T)
  save(fig, "gpu_summary", mode)


def fig_gpu_rd(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
  fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.07, hspace=0.32, wspace=0.14)
  for ax, f in zip(axs.flat, FIELDS):
    ser = []
    for c in GPU_CODECS[::-1]:
      pts = [r for r in gpu.get((f, c), []) if r["bits_per_value"] <= 24]
      if pts:
        main = c == "idx2 GPU"
        ser.append((c, pts, gpu_color(T, c), GPU_MARK[c], 2.4 if main else 1.4, "-", 5 if main else 3))
    lo = min(r["psnr_db"] for r in gpu[(f, "idx2 GPU")]) - 3
    ref = [r for r in cpu[f][CPU_REF] if lo <= float(r["psnr_db"]) <= 140]
    ser.append((f"{CPU_REF} (CPU)", ref, T["ref"], None, 1.6, (0, (4, 3)), 6))
    rd_panel(ax, ser, T)
    if f == "miranda/velocityx":
      ax.text(0.98, 0.04, "cuSZ spl / hicr / hitp do not accept f64", transform=ax.transAxes, ha="right", fontsize=8.5,
              color=T["ink2"])
    ax.set_title(FNAME[f], pad=6)
  hs = legend_handles(T) + [Line2D([], [], color=T["ref"], lw=1.6, ls=(0, (4, 3)), label=f"{CPU_REF} (CPU)")]
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.012, 0.915), ncol=6, fontsize=9.5, handlelength=2.4,
             columnspacing=1.6)
  head(fig, TITLE_RD, f"idx2 GPU at {ntol()} tolerances (10⁻² … 10⁻⁶ of the range); cuSZ 0.19 pipelines at the same "
       f"relative error bounds. Dashed: the CPU {CPU_REF} on the same field.", T, y=0.985)
  save(fig, "gpu_rd", mode)


def fig_gpu_speed(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 4, figsize=(13, 6.6), sharey="row")
  fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.09, hspace=0.42, wspace=0.10)
  top = max(max(r[k] for r in v) for v in gpu.values() for k in ("enc", "dec"))
  ymax = 100 * math.ceil(top / 100 + 0.2)
  for j, f in enumerate(FIELDS):
    for i, (k, kind) in enumerate((("enc", "Compression"), ("dec", "Decompression"))):
      ax = axs[i][j]
      for c in GPU_CODECS[::-1]:
        pts = sorted(gpu.get((f, c), []), key=lambda r: r["psnr_db"])
        if not pts:
          continue
        main = c == "idx2 GPU"
        ax.plot([r["psnr_db"] for r in pts], [r[k] for r in pts], color=gpu_color(T, c), marker=GPU_MARK[c], ms=5.5,
                mec=T["surface"], mew=0.9, lw=2.4 if main else 1.4, zorder=5 if main else 3)
      ax.set_ylim(0, ymax)
      ax.set_yticks(range(0, ymax, 100))
      clean(ax)
      if i == 0:
        ax.set_title(FNAME[f].split(" (")[0], pad=6)
      if j == 0:
        ax.set_ylabel(f"{kind}\nGB/s")
      if i == 1:
        ax.set_xlabel("PSNR (dB)")
  fig.legend(handles=legend_handles(T), loc="upper left", bbox_to_anchor=(0.008, 0.895), ncol=5, fontsize=9.5,
             handlelength=2.2, columnspacing=1.6)
  head(fig, TITLE_SPEED, "Device-resident data, no host transfers, best of 5 after a warm-up; RTX 6000 Ada; idx2 and "
       "cuSZ timed in one session.\nhitp and lrz compress faster at most points; lrz needs 6–17× more bits (previous figure).",
       T, y=0.985)
  save(fig, "gpu_speed", mode)


for m in ("light", "dark"):
  fig_gpu_summary(m)
  fig_gpu_rd(m)
  fig_gpu_speed(m)
print("ok")
