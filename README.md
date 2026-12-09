# Comparison figures for master with stream v7 (both idx2 modes, CPU and GPU)

This branch only holds benchmark figures of idx2 master (0f9f8fa, after #8, #9 and #10) against other codecs, the
data behind them and the script that draws them. It is PR #6's comparison redone now that progressive off is stream
v7 on the CPU and the GPU (progressive on is still format 1.2). It is not meant to be merged. The code that produces
the data is `bench/` on master (`bench/README.md`, `bench/repro.sh`). PR #6's figures (progressive off = stream v6)
are on the `bench-comparison-figures` branch.

| Figure | What it shows |
|---|---|
| `fig/cpu_bits-*.png` | Bits each CPU codec needs for the same PSNR, relative to each idx2 mode (BD-rate, 31 SDRBench fields) |
| `fig/cpu_speed-*.png` | idx2 throughput ÷ each codec's throughput at the same PSNR (1 and 16 threads), both modes |
| `fig/cpu_rd-*.png` | Rate-distortion curves on the four timed fields |
| `fig/gpu_summary-*.png` | idx2 on the GPU (both modes) vs the cuSZ 0.19 pipelines at the same PSNR: bits, compression and decompression speed |
| `fig/gpu_rd-*.png` | GPU rate-distortion curves, with the CPU's idx2 in the same mode (dashed; the curves coincide) |
| `fig/gpu_speed-*.png` | GPU compression and decompression GB/s against PSNR |

Each figure has a `-light` and a `-dark` variant. `fig/summary.json` holds the numbers behind every figure.

## Findings
Medians over the points; "n/m" = points (or fields) where idx2 wins.

**Bits at equal PSNR (CPU, BD-rate on 31 fields).** How many more bits the other codec needs than idx2:

| Codec | progressive on | progressive off (v7) | progressive off in PR #6 (v6) |
|---|---|---|---|
| SPERR | +14% (31/31) | +7.3% (28/31) | +8.5% (28/31) |
| tthresh | +60% (25/31) | +57% (25/31) | +57% (25/31) |
| SZ3 | +69% (26/31) | +67% (23/31) | +69% (23/31) |
| MGARD | +129% (31/31) | +129% (29/31) | +131% (29/31) |
| idx2 v1.0 | +167% (31/31) | +164% (31/31) | +164% (31/31) |
| SZx | +613% (29/29) | +651% (29/29) | +657% (29/29) |

Progressive on is unchanged (same files as in PR #6). Progressive off needs 2.4% more bits than progressive on
(median; on is smaller on all 31 fields; PR #6: 1.3%, 28/31). The gap is large on Hurricane's sparse moisture fields
(QGRAUP, CLOUD, QSNOW, QCLOUD, QICE: +35–54%, as with v6).

v7 against v6, point by point (same tolerances, same PSNR): median +0.25% bits. The gap grows as the rate drops: at
each field's lowest-rate point v7 is 0.6–17% larger (5% or more on 16 of 31 fields), as its fixed per-warp overhead
weighs more in a small stream. The extreme case is Nyx baryon_density at 84 dB: 4.4 KB → 13.4 KB (3×), which turns
its BD-rate against progressive on from −5.3% (v6) to +6.0%. Above 116 dB the PSNR moves by −0.37 … +0.14 dB on some fields: v7 picks the transform precision from the
standard deviation, v6 from the value range.

**CPU throughput at equal PSNR** (idx2 MB/s ÷ the other codec's; progressive on / off; 4 fields × 4 tolerances):

| Codec | 1 thread: compress | 1 thread: decompress | 16 threads: compress | 16 threads: decompress |
|---|---|---|---|---|
| SZx | 0.72× / 1.2× | 0.48× / 1.1× | 1.9× / 3.6× | 0.22× / 0.85× |
| SZ3 | 1.6× / 2.8× | 0.81× / 1.9× | (1 thread only) | |
| SPERR | 4.6× / 7.8× | 3.3× / 8.6× | 6.7× / 15× | 5.8× / 25× |
| idx2 v1.0 | 3.3× / 5.3× | 2.6× / 5.5× | (1 thread only) | |
| MGARD | 12× / 20× | 13× / 31× | (1 thread only) | |
| tthresh | 73× / 118× | 29× / 71× | 127× / 241× | 48× / 206× |

idx2 itself:

| | 1 thread: compress | 1 thread: decompress | 16 threads: compress | 16 threads: decompress |
|---|---|---|---|---|
| progressive off (v7) | 210–2,390 MB/s | 390–3,410 MB/s | 2,140–13,570 MB/s | 2,750–16,450 MB/s |
| progressive on | 150–1,640 MB/s | 150–2,100 MB/s | 960–7,570 MB/s | 950–6,600 MB/s |

- Progressive off is now faster than progressive on at every timed point: 1.6× / 2.3× (compress / decompress, 1
  thread) and 2.1× / 4.0× (16 threads). In PR #6 (v6) they ran at about the same speed.
- v7 against PR #6's v6 at the same points (MB/s ratio, geometric mean): 1.66× compress (1.03–2.07×) and 2.14×
  decompress (1.51–3.31×) on 1 thread; 1.67× (1.09–2.06×) and 3.24× (2.13–4.98×) on 16 threads. The smallest gains are
  compressing at 2⁻²⁰ on Miranda, Hurricane and SCALE (1.03–1.46×). Control: the other codecs' 1-thread MB/s are within ±1% of PR #6's session (geometric
  means 0.99–1.01); progressive on 1.04× / 1.01×.
- SZx: at 1 thread progressive off is faster at the median (compress 7/11 points, decompress 6/11); at 16 threads it
  compresses 3.6× faster and decompresses at 0.85× of SZx's speed (2/11). SZx needs 7.5× more bits.

**GPU (RTX 6000 Ada) against the cuSZ 0.19 pipelines at equal PSNR:**

| cuSZ pipeline | cuSZ bits ÷ idx2 bits (on / off) | progressive off: compress / decompress | progressive on: compress / decompress |
|---|---|---|---|
| lrz (default) | 12× / 12× (27/27) | 0.75× / 0.83× | 0.058× / 0.087× |
| spl | 7.0× / 6.9× (21/21) | 1.2× / 1.2× | 0.077× / 0.14× |
| hicr | 2.7× / 2.6× (21/21) | 2.0× / 1.6× | 0.12× / 0.17× |
| hitp | 5.6× / 5.6× (21/21) | 0.91× / 1.1× | 0.052× / 0.13× |

- Progressive off compresses at 48–279 GB/s and decompresses at 46–242 GB/s, about cuSZ's speed for 2.6–12× fewer
  bits. Against PR #6's GPU v6, at the same tolerances: 2.2% faster to compress and 4.5% faster to decompress
  (medians), 0.95% larger (+0.2 … +2.2%), same PSNR. Control: cuSZ's GB/s are within 1% of PR #6's session.
- Progressive on (1.9–46 GB/s compress, 4.3–30 GB/s decompress) also does host work, timed with it (16 threads): the
  separable-axes trial and writing its v1.2 files, then reading and assembling them to decode. Same bits as in PR #6.
- GPU against CPU at the same tolerances: progressive on, sizes within 0.14% and PSNR within 0.001 dB; progressive
  off, sizes within −0.6 … +1.2% and PSNR within 0.0004 dB. Both write stream v7 and each decodes the other's
  streams; the GPU encoder cuts its rANS warps at unit boundaries to fill the GPU, so its streams differ from the
  CPU's in the warp layout.
- Miranda (f64): only cuSZ's lrz accepts f64 input.

## Data

- `data/rd.csv`: CPU rate-distortion, exported by `bench/export_csv.py` from the `bench/bench.py` sweeps (31 fields).
  idx2 master 0f9f8fa (CPU-only `idx2App`): `--progressive 1` and `--progressive 0` with `IDX2_BENCH_META=1` (sizes
  = every file written, the `.idx2` metadata without the statistics text the encoder appends). The other codecs'
  sweeps are those of PR #1 (same codec builds); the original idx2 (v1.0, 0ce4423) with its metadata file added.
- `data/cpu_mem.jsonl` (+ `cpu_mem.info.json`): the CPU timing rows of `bench/cbench/speed.sh` (1 thread; 16
  threads, 3 rounds × 2 OpenMP wait policies), one per codec, field, setting (and policy, round);
  `data/speed.csv` / `data/speed_policy.json`: their export (see Method).
- `data/gpu_idx2.jsonl`, `data/gpu_cusz.jsonl`: GPU rows of `bench/gpu/session.sh` (idx2Bench `gpu12` / `gpu7`,
  `bench/gpu/cusz_bench.cu`), 3 rounds.
- `progress_idx2_figures7.md`: the log of this round (steps, checks against PR #6's data).

## Method

As in PR #6 (`bench-comparison-figures` README), with idx2Bench modes `cpu7` / `gpu7` for progressive off:

- BD-rate: log2(bits/value) against PSNR, averaged over 40–140 dB where both curves overlap (`rdlib.py`).
- Speed ratios: the other codec's MB/s interpolated (log-linear in PSNR) at each idx2 point's PSNR, no
  extrapolation beyond its own settings.
- CPU timing: no file I/O, the same rules for every codec. The raw field is in memory before anything is timed; a
  timed compress is the library's call from the in-memory input to a stream in memory, a timed decompress the call
  from that stream to the samples in memory; a warm-up, then the best of 3 runs.
  - idx2 master: `idx2Bench` (CPU-only build): `cpu12` (progressive on: the v1.2 files go to an in-memory file store
    and are decoded from it) and `cpu7` (progressive off).
  - Original idx2, SZ3, SZx, SPERR, MGARD-X, tthresh: the harnesses of PR #6 (`bench/cbench`), same settings.
  - Settings timed: idx2 / SZ3 / MGARD at 2⁻⁸, 2⁻¹², 2⁻¹⁶, 2⁻²⁰ of the value range, SZx at 10⁻² … 10⁻⁵ of the range,
    SPERR / tthresh at target PSNR 60, 80, 100, 120; fields Miranda velocityx (f64), Hurricane TC, Nyx temperature,
    SCALE T (f32).
  - 1 thread: every codec on the idlest core (picked at the start of the session). 16 threads: idx2, SZx (fast mode
    4), SPERR, tthresh; 3 rounds, each codec under both OpenMP wait policies, each invocation on the 16 idlest
    physical cores picked right before it; a point keeps its best time; each codec is shown under its faster policy
    (`data/speed_policy.json`). This session ran overnight on a quieter machine: both policies are within 1% for
    idx2, SPERR and tthresh (PR #6: idx2 1.3–1.7× slower under the default policy), and another round reproduces a
    point's best time within 3–9% (median, policies shown).
- GPU timing: input and output on the device, best of 5 after a warm-up, RTX 6000 Ada (GPU 1), idx2 and cuSZ in one
  session, 3 rounds (best over the rounds; host part on the 16 idlest cores, `OMP_WAIT_POLICY=passive`).
- Progressive off codes at most 32 bit planes per unit: it refuses the sweep's tightest 1–3 tolerances on most
  fields (216 points vs 275 for progressive on; its curves stop at 130–190 dB, progressive on's at 152–199 dB).
  BD-rates use only the PSNR range both curves cover.
- Machine: AMD Threadripper PRO 3975WX (32 cores, Zen 2), 256 GB, Ubuntu 24.04, gcc 13; shared with other users.

Regenerate: `python -I make_figures.py .` (matplotlib; `titles.json` holds the figure titles). From scratch on
master: `bash bench/repro.sh` (see `bench/README.md`).
