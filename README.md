# Comparison figures for master (both idx2 modes, CPU and GPU)

This branch only holds benchmark figures of idx2 master (1d3ca15, after the format cleanup) against other codecs,
the data behind them and the script that draws them: the PR #1 comparison set redone with both idx2 modes,
progressive on (format 1.2) and progressive off (stream v6), on the CPU and on the GPU. It is not meant to be merged.
The code that produces the data is `bench/` on the `bench-comparison` branch (`bench/README.md`).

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

| Codec | progressive on | progressive off |
|---|---|---|
| SPERR | +14% (31/31) | +8.5% (28/31) |
| tthresh | +60% (25/31) | +57% (25/31) |
| SZ3 | +69% (26/31) | +69% (23/31) |
| MGARD | +129% (31/31) | +131% (29/31) |
| idx2 v1.0 | +167% (31/31) | +164% (31/31) |
| SZx | +613% (29/29) | +657% (29/29) |

Progressive off needs 1.3% more bits than progressive on (median; on is smaller on 28/31 fields). The gap is
large on Hurricane's sparse moisture fields (QCLOUD, QICE, QSNOW, QGRAUP, CLOUD: +33–54%); off is smaller on three
Nyx fields (up to −5.3%, baryon_density).

**CPU throughput at equal PSNR** (idx2 MB/s ÷ the other codec's; progressive on / off; 4 fields × 4 tolerances):

| Codec | 1 thread: compress | 1 thread: decompress | 16 threads: compress | 16 threads: decompress |
|---|---|---|---|---|
| SZx | 0.69× / 0.64× | 0.48× / 0.55× | 1.9× / 2.1× | 0.26× / 0.29× |
| SZ3 | 1.6× / 1.6× | 0.81× / 0.98× | (1 thread only) | |
| SPERR | 4.5× / 4.1× | 3.4× / 3.7× | 6.5× / 9.6× | 5.6× / 7.0× |
| idx2 v1.0 | 3.1× / 3.1× | 2.6× / 3.0× | (1 thread only) | |
| MGARD | 11× / 11× | 13× / 16× | (1 thread only) | |
| tthresh | 70× / 66× | 30× / 33× | 125× / 142× | 48× / 53× |

idx2 itself: 150–1,500 MB/s compress and 150–2,250 MB/s decompress on 1 thread, 900–8,900 and 950–7,700 MB/s on 16
threads (progressive off is 1.3× / 1.2× faster than on at 16 threads, the same speed to compress and 1.1× faster to
decompress on 1 thread). SZx is the fastest codec but needs 7× more bits; SZ3 compresses slower and decompresses at
about the same speed as idx2 for 1.7× more bits.

**GPU (RTX 6000 Ada) against the cuSZ 0.19 pipelines at equal PSNR** (both idx2 modes write the same bits on the GPU
as on the CPU: at the same tolerances the sizes agree within 0.15% and the PSNR within 0.001 dB):

| cuSZ pipeline | cuSZ bits ÷ idx2 bits | progressive off: compress / decompress | progressive on: compress / decompress |
|---|---|---|---|
| lrz (default) | 12× (27/27) | 0.74× / 0.80× | 0.057× / 0.087× |
| spl | 7.0× (21/21) | 1.1× / 1.1× | 0.061× / 0.14× |
| hicr | 2.6–2.7× (21/21) | 1.9× / 1.5× | 0.11× / 0.17× |
| hitp | 5.6× (21/21) | 0.86× / 1.0× | 0.048× / 0.13× |

Progressive off compresses at 47–277 GB/s and decompresses at 44–227 GB/s, about cuSZ's speed for 2.6–12× fewer
bits. Progressive on (1.8–45 GB/s compress, 4–29 GB/s decompress) also does host work, timed with it (16 threads):
the separable-axes trial and writing its v1.2 files, then reading and assembling them to decode. Miranda (f64): only
cuSZ's lrz accepts f64 input.

## Data

- `data/rd.csv`: CPU rate-distortion, exported by `bench/export_csv.py` from the `bench/bench.py` sweeps (31 fields).
  idx2 master: `--progressive 1` and `--progressive 0` with `IDX2_BENCH_META=1` (sizes = every file written, the
  `.idx2` metadata without the statistics text the encoder appends). The other codecs' sweeps are those of PR #1
  (same codec builds); the original idx2 (v1.0, 0ce4423) with its metadata file added.
- `data/cpu_mem1t.jsonl` (1 thread) and `data/cpu_mem16.jsonl` (16 threads, 3 rounds x 2 OpenMP wait policies): the
  CPU timing rows of `bench/cbench/speed.sh`, one per codec, field, setting (and policy, round);
  `data/speed.csv` / `data/speed_policy.json`: their export (see Method).
- `data/gpu_idx2.jsonl`, `data/gpu_cusz.jsonl`: GPU rows of `bench/gpu/session.sh` (idx2Bench `gpu12` / `gpu6`,
  `bench/gpu/cusz_bench.cu`), 3 rounds.

## Method

- BD-rate: log2(bits/value) against PSNR, averaged over 40–140 dB where both curves overlap (`rdlib.py`).
- Speed ratios: the other codec's MB/s interpolated (log-linear in PSNR) at each idx2 point's PSNR, no
  extrapolation beyond its own settings.
- CPU timing: no file I/O and the same rules for every codec. The raw field is read into memory before anything is
  timed; a timed compress is the library's call from the in-memory input to a stream in memory; a timed decompress
  is the library's call from that stream to the samples in memory; a warm-up, then the best of 3 runs; the same
  environment for every process.
  - idx2 master: `idx2Bench` (`Source/Applications/idx2Bench.cpp`, CPU-only build): `cpu12` (progressive on: the
    v1.2 files go to an in-memory file store and are decoded from it) and `cpu6` (progressive off).
  - the original idx2: `idx2BenchV10` (0ce4423 with master's in-memory file store; `bench/cbench/idx2v10_memfiles.patch`).
  - SZ3, SZx, SPERR, MGARD-X, tthresh: one harness each (`bench/cbench/cb_*.cpp`), linked to the library the
    codec's tool uses, with the tool's settings and compile flags. `bench/cbench/check.py`: each harness writes the
    same stream sizes and PSNR as the tool (2 fields × 2 points per codec, SZx in both of its modes).
  - Settings timed: idx2 / SZ3 / MGARD at 2⁻⁸, 2⁻¹², 2⁻¹⁶, 2⁻²⁰ of the value range, SZx at 10⁻² … 10⁻⁵ of the range,
    SPERR / tthresh at target PSNR 60, 80, 100, 120; fields Miranda velocityx (f64), Hurricane TC, Nyx temperature,
    SCALE T (f32).
  - 1 thread: every codec on the idlest core of the machine (picked at the start of the session).
  - 16 threads: idx2, SZx (fast mode 4, its OpenMP mode; the szx tool's help text swaps modes 3 and 4, and 3 is
    serial), SPERR (it splits the volume into its tool's default 256³ chunks: Miranda, 384×384×256, is one chunk and
    gets no speedup), tthresh. SZ3, MGARD and the original idx2 are single-threaded. 3 rounds; in each round, per
    field, every codec under both OpenMP wait policies (libgomp's default spins; `OMP_WAIT_POLICY=passive`), each
    invocation on the 16 idlest physical cores picked right before it, the codec and policy orders rotated from
    round to round. A point keeps its best time over the rounds; each codec is shown under its faster policy
    (geometric mean of sqrt(encode × decode MB/s); SPERR, idx2 both modes: passive; SZx, tthresh: default; within
    2% for SPERR, SZx and tthresh). `data/speed_policy.json` has the scores and the spread of the rounds: for the
    policies shown, another round reproduces a point's best time within 2–9% (median; at most 1.5×, SZx).
  - The machine is shared: one busy core holds up a whole parallel loop. A round that met another user's job was
    up to 22× slower for idx2 at 16 threads (40–400 ms per call) and up to 2× for the others (seconds per call);
    the best over rounds removes it. Under libgomp's default policy idx2's 16-thread times jump between ~1× and
    ~4× of the passive time from round to round: programs that link the idx2 library should set
    `OMP_WAIT_POLICY=passive` as `idx2App` does.
  - PR #1 timed whole commands (incl. reading and writing files and process start; MGARD's `mgard-x -z` also
    decompresses and computes error statistics after compressing): these numbers are not comparable with those.
- GPU timing: input and output on the device, best of 5 after a warm-up, RTX 6000 Ada (GPU 1), idx2 and cuSZ in one
  session, 3 rounds (best over the rounds; the host part on the 16 idlest cores picked right before each
  invocation, `OMP_WAIT_POLICY=passive`). Progressive on writes its v1.2 files from the host (16 threads) into the
  in-memory store: that work is timed.
- Machine: AMD Threadripper PRO 3975WX (32 cores, Zen 2), 256 GB, Ubuntu 24.04, gcc 13; shared with other users.

Regenerate: `python -I make_figures.py .` (matplotlib; `titles.json` holds the figure titles).
