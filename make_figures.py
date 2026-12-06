"""Figures for the unified-codec PR: sizes and in-memory encode / decode speeds of progressive on / off on the CPU and
the GPU, against master (CPU v1.2, GPU v5).
Usage: python -I make_figures.py <dir>   (reads <dir>/data/membench_*.jsonl, writes <dir>/fig/<name>-{light,dark}.png
and <dir>/fig/summary.json)

Data: progressive on on the CPU against master (cpu12, both builds) from membench_sweep.jsonl (1 and 16 threads: 2
rounds) and membench_extra.jsonl (16 threads: 3 more rounds); everything else from membench_d.jsonl (measured after the
progressive-off stream moved to symbol set D: master gpu6, this branch's cpu12 + cpu6 at 1 thread (2 rounds) and 16
threads, gpu12, gpu6 (5 rounds)). The earlier files' other rows (membench_gpu3.jsonl and older) are kept for reference,
not drawn."""
import json, math, os, sys, collections, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, NullFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

W = sys.argv[1]
D = os.path.join(W, "data")
OUT = os.path.join(W, "fig")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- themes (reference palette, both modes validated)
THEMES = {
  "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", band="#f1f1f1",
                cat=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]),
  "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747", band="#262626",
               cat=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"]),
}
FIELDS = ["miranda-velocityx", "hurricane-TC", "nyx-temperature", "scale-T"]
FNAME = {"miranda-velocityx": "Miranda velocityx (f64, 384×384×256)", "hurricane-TC": "Hurricane TC (f32, 500×500×100)",
         "nyx-temperature": "Nyx temperature (f32, 512³)", "scale-T": "SCALE T (f32, 1200×1200×98)"}
FSHORT = {f: FNAME[f].split(" (")[0] for f in FIELDS}
FMARK = {"miranda-velocityx": "o", "hurricane-TC": "s", "nyx-temperature": "^", "scale-T": "D"}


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


def head(fig, title, sub, T, y=0.985):
  fig.text(0.012, y, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=T["ink"])
  fig.text(0.012, y - 0.045 * (6.0 / fig.get_figheight()) * (1 + 1.05 * title.count("\n")), sub, ha="left", va="top",
           fontsize=9.5, color=T["ink2"])


def save(fig, name, mode):
  fig.savefig(os.path.join(OUT, f"{name}-{mode}.png"), dpi=170)
  plt.close(fig)


# ---------------------------------------------------------------- data
# rows: (tag, mode, field, threads, k) -> best / median ms over every timed run (warm-ups dropped), bytes, psnr
runs = collections.defaultdict(lambda: dict(enc=[], dec=[], bytes=set(), psnr=set(), raw=None))


def rows():
  for fn in ("membench_sweep.jsonl", "membench_extra.jsonl", "membench_d.jsonl"):
    for l in open(os.path.join(D, fn)):
      if not l.startswith("{"):
        continue
      r = json.loads(l)
      if fn != "membench_d.jsonl":
        if r["mode"] != "cpu12":
          continue  # (the earlier files: only progressive on on the CPU, for the comparison with master)
        r["tag"] += "0"
      yield r


for r in rows():
  if r["error"]:
    print("error row:", r["tag"], r["mode"], r["field"], r["k"], r["error"])
    continue
  x = runs[(r["tag"], r["mode"], r["field"], r["threads"], r["k"])]
  x["enc"] += r["enc_all"][1:]
  x["dec"] += r["dec_all"][1:]
  x["bytes"].add(r["bytes"])
  x["psnr"].add(r["psnr"])
  x["raw"] = r["raw_bytes"]
  x["n"] = r["dims"][0] * r["dims"][1] * r["dims"][2]

P = {}
for key, x in runs.items():
  if len(x["bytes"]) != 1:
    print("sizes differ between rounds:", key, sorted(x["bytes"]))
  P[key] = dict(bytes=max(x["bytes"]), psnr=max(x["psnr"]), bpv=8 * max(x["bytes"]) / x["n"],
                enc=min(x["enc"]), dec=min(x["dec"]), enc_med=st.median(x["enc"]), dec_med=st.median(x["dec"]),
                enc_gbs=x["raw"] / min(x["enc"]) / 1e6, dec_gbs=x["raw"] / min(x["dec"]) / 1e6, nrun=len(x["enc"]))
KS = sorted({k[4] for k in P})

# the configurations: (tag, mode, threads)
C = {
  "master v1.2 CPU 1t": ("master0", "cpu12", 1), "master v1.2 CPU 16t": ("master0", "cpu12", 16),
  "on CPU 1t vs master": ("unified0", "cpu12", 1), "on CPU 16t vs master": ("unified0", "cpu12", 16),
  "on CPU 1t": ("unified", "cpu12", 1), "on CPU 16t": ("unified", "cpu12", 16),
  "off CPU 1t": ("unified", "cpu6", 1), "off CPU 16t": ("unified", "cpu6", 16),
  "master v5 GPU": ("master", "gpu6", 0), "off GPU": ("unified", "gpu6", 0), "on GPU": ("unified", "gpu12", 0),
}


def get(c, f, k):
  t, m, th = C[c]
  return P.get((t, m, f, th, k))


def bytes_at(c, f, p):
  """bytes of configuration c on field f at PSNR p: log-linear between its tolerances, None outside its range"""
  pts = sorted((x["psnr"], x["bytes"]) for k in KS for x in [get(c, f, k)] if x)
  if not pts or p < pts[0][0] or p > pts[-1][0]:
    return None
  for (pa, ba), (pb, bb) in zip(pts, pts[1:]):
    if pa <= p <= pb:
      t = (p - pa) / (pb - pa) if pb > pa else 0
      return math.exp(math.log(ba) + t * (math.log(bb) - math.log(ba)))
  return pts[0][1]


def ratio(a, b, f, k, what):
  """what: 'bytes' -> bytes a / bytes b at a's PSNR (the same tolerance when the PSNRs agree within 0.005 dB, else b
  interpolated along its curve); 'enc' / 'dec' -> speed a / speed b (= time b / time a)"""
  x, y = get(a, f, k), get(b, f, k)
  if not x or not y:
    return None
  if what != "bytes":
    return y[what] / x[what]
  if abs(x["psnr"] - y["psnr"]) <= 0.005:
    return x["bytes"] / y["bytes"]
  yb = bytes_at(b, f, x["psnr"])
  return x["bytes"] / yb if yb else None


summary = collections.OrderedDict()


def collect(name, a, b, what):
  v = [(f, k, ratio(a, b, f, k, what)) for f in FIELDS for k in KS]
  v = [(f, k, r) for f, k, r in v if r is not None]
  if v:
    rs = [r for _, _, r in v]
    lo = min(v, key=lambda t: t[2])
    hi = max(v, key=lambda t: t[2])
    summary[name] = dict(n=len(rs), min=lo[2], min_at=f"{lo[0]} k{lo[1]}", max=hi[2], max_at=f"{hi[0]} k{hi[1]}",
                         median=st.median(rs), geomean=math.exp(sum(math.log(r) for r in rs) / len(rs)))
    if what == "bytes":
      dp = [get(a, f, k)["psnr"] - get(b, f, k)["psnr"] for f, k, _ in v]
      summary[name]["psnr_diff_db"] = [min(dp), max(dp)]
  return v


# ---------------------------------------------------------------- panels
def kaxis(ax, label=True):
  ax.set_xticks(KS)
  ax.set_xticklabels([f"$2^{{-{k}}}$" for k in KS], fontsize=8.5)
  ax.set_xlim(KS[0] - 0.6, KS[-1] + 0.6)
  if label:
    ax.set_xlabel("tolerance (× value range)")


def ratio_panel(ax, T, a, b, what, ylab, band=None, log=False, ticks=None, name=None):
  if band:
    ax.axhspan(band[0], band[1], color=T["band"], zorder=0, lw=0)
  ax.axhline(1, color=T["axis"], lw=1.2, zorder=1)
  vals = []
  for i, f in enumerate(FIELDS):
    pts = [(k, ratio(a, b, f, k, what)) for k in KS]
    pts = [(k, r) for k, r in pts if r is not None]
    if not pts:
      continue
    vals += [r for _, r in pts]
    ax.plot([k for k, _ in pts], [r for _, r in pts], color=T["cat"][i], marker=FMARK[f], ms=5.5, mec=T["surface"],
            mew=0.9, lw=1.8, zorder=3)
  if name:
    collect(name, a, b, what)
  if log:
    ax.set_yscale("log", base=2)
    if ticks:
      ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}×"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
  else:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:.2f}×"))
    if vals:
      lo, hi = min(vals + ([band[0]] if band else [])), max(vals + ([band[1]] if band else []))
      pad = 0.12 * (hi - lo) + 0.005
      ax.set_ylim(lo - pad, hi + pad)
  ax.set_ylabel(ylab)
  kaxis(ax)
  clean(ax)
  return vals


def field_legend(fig, T, y, extra=()):
  hs = [Line2D([], [], color=T["cat"][i], marker=FMARK[f], ms=6, lw=1.8, mec=T["surface"], label=FNAME[f])
        for i, f in enumerate(FIELDS)] + list(extra)
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.008, y), ncol=len(hs), fontsize=9.5, handlelength=2.2,
             columnspacing=1.6)


def band_handle(T, txt="±5%"):
  return Patch(facecolor=T["band"], edgecolor=T["axis"], lw=0.6, label=txt)


def pct(r):
  return f"{100 * (r - 1):+.1f}%"


N1 = min(x["nrun"] for k, x in P.items() if k[3] == 1)
NM = min(x["nrun"] for k, x in P.items() if k[3] != 1)
METHOD = (f"Data in memory (no file system calls timed); best of {N1} (1 thread) / {NM} (16 threads, GPU) warm runs; "
          "RTX 6000 Ada; Threadripper PRO 3975WX, cores pinned.")


# ---------------------------------------------------------------- figure 1: CPU progressive on vs master v1.2
def fig_cpu_on(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
  fig.subplots_adjust(left=0.065, right=0.99, top=0.80, bottom=0.08, hspace=0.45, wspace=0.26)
  for i, th in enumerate((1, 16)):
    a, b = f"on CPU {th}t vs master", f"master v1.2 CPU {th}t"
    ratio_panel(axs[i][0], T, a, b, "bytes", "bytes ÷ master's", band=(0.95, 1.05), name=f"cpu_on_vs_master {th}t bytes")
    ratio_panel(axs[i][1], T, a, b, "enc", "encode speed ÷ master's", band=(0.95, 1.05),
                name=f"cpu_on_vs_master {th}t enc")
    ratio_panel(axs[i][2], T, a, b, "dec", "decode speed ÷ master's", band=(0.95, 1.05),
                name=f"cpu_on_vs_master {th}t dec")
    for j, w in enumerate(("Size", "Encode speed", "Decode speed")):
      axs[i][j].set_title(f"{w}, {th} thread{'s' if th > 1 else ''}", pad=6)
  same = all(ratio("on CPU 1t vs master", "master v1.2 CPU 1t", f, k, "bytes") == 1 for f in FIELDS for k in KS) and \
         all(ratio("on CPU 16t vs master", "master v1.2 CPU 16t", f, k, "bytes") == 1 for f in FIELDS for k in KS)
  e = [summary[f"cpu_on_vs_master {t}t {w}"] for t in (1, 16) for w in ("enc", "dec")]
  lo, hi = min(x["min"] for x in e), max(x["max"] for x in e)
  field_legend(fig, T, 0.895, [band_handle(T)])
  head(fig, f"CPU, progressive on (v1.2 files) vs master's v1.2: {'identical bytes; ' if same else ''}"
       f"encode / decode speed {pct(lo)} … {pct(hi)}",
       "Above 1× = this branch faster (speed) or larger (size). Same tolerance and code path; shaded: ±5%. On this shared "
       "machine one 16-thread configuration's runs spread over ±15%.\n" + METHOD, T)
  save(fig, "cpu_on_vs_master", mode)


# ---------------------------------------------------------------- figure 2: GPU progressive off (v6) vs master v5
def fig_gpu_off(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
  fig.subplots_adjust(left=0.065, right=0.99, top=0.655, bottom=0.14, wspace=0.26)
  a, b = "off GPU", "master v5 GPU"
  ratio_panel(axs[0], T, a, b, "bytes", "bytes ÷ master's", band=(0.95, 1.05), name="gpu_off_vs_v5 bytes")
  ratio_panel(axs[1], T, a, b, "enc", "encode speed ÷ master's", band=(0.95, 1.05), name="gpu_off_vs_v5 enc")
  ratio_panel(axs[2], T, a, b, "dec", "decode speed ÷ master's", band=(0.95, 1.05), name="gpu_off_vs_v5 dec")
  for ax, w in zip(axs, ("Size (stream v6 ÷ v5)", "Encode speed", "Decode speed")):
    ax.set_title(w, pad=6)
  s, e, d = summary["gpu_off_vs_v5 bytes"], summary["gpu_off_vs_v5 enc"], summary["gpu_off_vs_v5 dec"]
  field_legend(fig, T, 0.80, [band_handle(T)])
  head(fig, f"GPU, progressive off (stream v6) vs master's v5: {100 * (1 - s['max']):.1f}–{100 * (1 - s['min']):.1f}% "
       f"smaller; encode speed {pct(e['min'])} … {pct(e['max'])}, decode {pct(d['min'])} … {pct(d['max'])}",
       "Same tolerance (PSNR within 0.001 dB). Data and stream on the device; codec set up once (Init not timed). "
       "Shaded: ±5%.\n" + METHOD, T)
  save(fig, "gpu_off_vs_v5", mode)


# ---------------------------------------------------------------- figure 3: progressive on vs off
def fig_onoff(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(3, 3, figsize=(13, 10.4))
  fig.subplots_adjust(left=0.065, right=0.99, top=0.835, bottom=0.06, hspace=0.50, wspace=0.26)
  rows = (("CPU, 1 thread", "off CPU 1t", "on CPU 1t", "cpu1"), ("CPU, 16 threads", "off CPU 16t", "on CPU 16t", "cpu16"),
          ("GPU", "off GPU", "on GPU", "gpu"))
  for i, (lab, a, b, nm) in enumerate(rows):
    ratio_panel(axs[i][0], T, a, b, "bytes", "bytes off ÷ on", band=(0.95, 1.05), name=f"onoff {nm} bytes")
    log = nm == "gpu"
    tk = [1, 2, 4, 8, 16, 32, 64] if log else None
    ratio_panel(axs[i][1], T, a, b, "enc", "encode speed off ÷ on", log=log, ticks=tk, name=f"onoff {nm} enc")
    ratio_panel(axs[i][2], T, a, b, "dec", "decode speed off ÷ on", log=log, ticks=tk, name=f"onoff {nm} dec")
    for j, w in enumerate(("Size", "Encode speed", "Decode speed")):
      axs[i][j].set_title(f"{w}, {lab}", pad=6)
  g = summary
  field_legend(fig, T, 0.888)
  slo = min(g[f'onoff {n} bytes']['min'] for n in ('cpu1', 'cpu16', 'gpu'))
  shi = max(g[f'onoff {n} bytes']['max'] for n in ('cpu1', 'cpu16', 'gpu'))
  head(fig, f"Progressive off (stream v6) vs on (v1.2 files): {100 * (1 - slo):.1f}% smaller to {100 * (shi - 1):.1f}% "
       f"larger; on the GPU off is {g['onoff gpu enc']['min']:.0f}–{g['onoff gpu enc']['max']:.0f}× faster to encode, "
       f"{g['onoff gpu dec']['min']:.0f}–{g['onoff gpu dec']['max']:.0f}× to decode",
       "Above 1× = progressive off larger (size) or faster (speed). Same tolerance; sizes at equal PSNR (at 2⁻¹⁸, where v6 "
       "is 0.04–0.47 dB lower, progressive on's size is interpolated).\nGPU progressive on writes and reads the v1.2 "
       "files in host memory (the host assembles the chunks); GPU progressive off keeps the stream on the device.\n"
       + METHOD, T)
  save(fig, "onoff", mode)


# ---------------------------------------------------------------- figure 4: CPU 16 threads vs GPU
def fig_cpu_gpu(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 2, figsize=(12, 7.8))
  fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.08, hspace=0.45, wspace=0.18)
  tk = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
  for i, (lab, g, c, nm) in enumerate((("progressive on (v1.2 files)", "on GPU", "on CPU 16t", "on"),
                                       ("progressive off (stream v6)", "off GPU", "off CPU 16t", "off"))):
    for j, (w, wl) in enumerate((("enc", "Encode"), ("dec", "Decode"))):
      ratio_panel(axs[i][j], T, g, c, w, "GPU speed ÷ CPU 16 threads", log=True, ticks=tk, name=f"gpu_vs_cpu16 {nm} {w}")
      axs[i][j].set_title(f"{wl}, {lab}", pad=6)
  # common y range
  lo = min(ax.get_ylim()[0] for ax in axs.flat)
  hi = max(ax.get_ylim()[1] for ax in axs.flat)
  for ax in axs.flat:
    ax.set_ylim(lo, hi)
  g = summary
  field_legend(fig, T, 0.895)
  head(fig, f"GPU vs 16 CPU threads: progressive off {g['gpu_vs_cpu16 off enc']['min']:.0f}–"
       f"{g['gpu_vs_cpu16 off enc']['max']:.0f}× faster to encode, {g['gpu_vs_cpu16 off dec']['min']:.0f}–"
       f"{g['gpu_vs_cpu16 off dec']['max']:.0f}× to decode; progressive on {g['gpu_vs_cpu16 on enc']['min']:.1f}–"
       f"{g['gpu_vs_cpu16 on enc']['max']:.1f}× to encode, {g['gpu_vs_cpu16 on dec']['min']:.1f}–{g['gpu_vs_cpu16 on dec']['max']:.1f}× to decode",
       "Log scale. GPU: samples on the device (progressive on: the v1.2 files in host memory, written and read by the "
       "host; off: the stream on the device).\nCPU: 16 threads, everything in host memory. " + METHOD, T)
  save(fig, "cpu16_vs_gpu", mode)


# ---------------------------------------------------------------- figure 5: throughput overview (absolute)
OVER = [("on CPU 1t", "on, CPU 1 thread"), ("off CPU 1t", "off, CPU 1 thread"), ("on CPU 16t", "on, CPU 16 threads"),
        ("off CPU 16t", "off, CPU 16 threads"), ("on GPU", "on, GPU"), ("off GPU", "off, GPU")]
OMARK = ["o", "s", "o", "s", "o", "s"]


def fig_overview(mode):
  T = THEMES[mode]
  style(T)
  fig, axs = plt.subplots(2, 4, figsize=(14, 7.4), sharey=True)
  fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.09, hspace=0.42, wspace=0.08)
  for j, f in enumerate(FIELDS):
    for i, (w, wl) in enumerate((("enc_gbs", "Encode"), ("dec_gbs", "Decode"))):
      ax = axs[i][j]
      for s, (c, lab) in enumerate(OVER):
        pts = [(k, get(c, f, k)) for k in KS]
        pts = [(k, x[w]) for k, x in pts if x]
        ax.plot([k for k, _ in pts], [v for _, v in pts], color=T["cat"][s], marker=OMARK[s], ms=5, mec=T["surface"],
                mew=0.8, lw=1.8, ls="-" if "off" in c else (0, (4, 2)), zorder=3)
      ax.set_yscale("log", base=10)
      ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30, 100, 300]))
      ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
      ax.yaxis.set_minor_locator(NullLocator())
      ax.yaxis.set_minor_formatter(NullFormatter())
      kaxis(ax, label=i == 1)
      ax.set_xticks(KS[::2])
      ax.set_xticklabels([f"$2^{{-{k}}}$" for k in KS[::2]], fontsize=8.5)
      clean(ax)
      if i == 0:
        ax.set_title(FSHORT[f], pad=6)
      if j == 0:
        ax.set_ylabel(f"{wl} GB/s (log)")
  hs = [Line2D([], [], color=T["cat"][s], marker=OMARK[s], ms=6, lw=1.8, mec=T["surface"],
               ls="-" if "off" in c else (0, (4, 2)), label=lab) for s, (c, lab) in enumerate(OVER)]
  fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.008, 0.895), ncol=6, fontsize=9.5, handlelength=2.6,
             columnspacing=1.4)
  head(fig, "Throughput of the unified codec: progressive on (dashed) and off (solid), CPU and GPU",
       "GB/s of input samples. " + METHOD, T)
  save(fig, "overview", mode)


for m in ("light", "dark"):
  fig_cpu_on(m)
  fig_gpu_off(m)
  fig_onoff(m)
  fig_cpu_gpu(m)
  fig_overview(m)

# per field extremes for the PR text
summary["points"] = {f"{c} {f} k{k}": dict(bytes=x["bytes"], psnr=x["psnr"], bpv=round(x["bpv"], 4),
                                           enc_ms=x["enc"], dec_ms=x["dec"], enc_med_ms=x["enc_med"],
                                           dec_med_ms=x["dec_med"], enc_gbs=round(x["enc_gbs"], 4),
                                           dec_gbs=round(x["dec_gbs"], 4), runs=x["nrun"])
                     for c in C for f in FIELDS for k in KS for x in [get(c, f, k)] if x}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
for k, v in summary.items():
  if k != "points":
    print(f"{k:34s} n {v['n']:3d} min {v['min']:.4f} ({v['min_at']}) max {v['max']:.4f} ({v['max_at']}) "
          f"median {v['median']:.4f} geomean {v['geomean']:.4f}" + (f" psnr diff {v['psnr_diff_db']}" if "psnr_diff_db" in v else ""))
