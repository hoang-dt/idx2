# Figures for the idx2 v1.2 PR (CPU)

This branch only holds the benchmark figures shown in the `cpu-v12` pull request, the data behind them and the
script that draws them. It is not meant to be merged.

| Figure | What it shows |
|---|---|
| `fig/cpu_bits-*.png` | Bits each codec needs for the same PSNR, relative to idx2 v1.2 (BD-rate, 31 SDRBench fields) |
| `fig/cpu_speed-*.png` | idx2 v1.2 throughput ÷ each codec's throughput at the same PSNR (1 and 16 threads) |
| `fig/cpu_rd-*.png` | Rate-distortion curves on the four timed fields |

Each figure has a `-light` and a `-dark` variant (the PR picks one from the reader's GitHub theme).
"idx2 v1.0" is the original idx2 (`idx2 (original)` in the CSV files).

## Data

- `data/rd.csv`: exported by `bench/export_csv.py` from the benchmark results (`bench/bench.py`; Threadripper PRO
  3975WX, Ubuntu 24.04). idx2 v1.2 is `cpu-v12` at commit 9a717e7 (sweep `results/v12h`); the other codecs and
  idx2 v1.0 / v1.1 come from the earlier sweeps. idx2 sizes include the metadata file (`.idx2`) and, for v1.2, the
  per-field significance model (`model.bin`).
- `data/speed.csv`: idx2 v1.2, idx2 v1.0, SZx, SZ3, SPERR, MGARD and tthresh timed in one session, alone on the
  machine (`bench/run_speed.sh`, `results/speed_v12.jsonl`): whole command including I/O, input in the page
  cache, best of 3 (idx2, SZx), 2 (SZ3, SPERR at 16 threads) or 1 (the slow codecs).

## Method

- BD-rate: log2(bits/value) against PSNR, averaged over 40–140 dB where both curves overlap (`rdlib.py`, the same
  method as `bench/analyze.py`).
- Speed: the other codec's MB/s is interpolated (log-linear in PSNR) at each idx2 v1.2 PSNR, without extrapolating
  beyond its own settings (as `bench/speedcmp.py`).

Regenerate: `python -I make_figures.py .` (matplotlib).
