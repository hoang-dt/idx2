# Figures for PR #1 (idx2 v1.1 on the CPU, idx2 on the GPU)

This branch only holds the benchmark figures shown in https://github.com/hoang-dt/idx2/pull/1, the data behind them
and the script that draws them. It is not meant to be merged.

| Figure | What it shows |
|---|---|
| `fig/cpu_bits-*.png` | Bits each CPU codec needs for the same PSNR, relative to idx2 v1.1 (BD-rate, 31 SDRBench fields) |
| `fig/cpu_speed-*.png` | idx2 v1.1 throughput ÷ each codec's throughput at the same PSNR (1 and 16 threads) |
| `fig/cpu_rd-*.png` | Rate-distortion curves on the four timed fields |
| `fig/gpu_summary-*.png` | idx2 GPU vs the cuSZ 0.19 pipelines at the same PSNR: bits, compression and decompression speed |
| `fig/gpu_rd-*.png` | GPU rate-distortion curves, with the CPU idx2 v1.1 for reference |
| `fig/gpu_speed-*.png` | GPU compression and decompression GB/s against PSNR |

Each figure has a `-light` and a `-dark` variant (the PR picks one from the reader's GitHub theme).

## Data

- `data/rd.csv`, `data/speed.csv`: CPU runs, exported by `bench/export_csv.py` from the benchmark results
  (`bench/bench.py`; Threadripper PRO 3975WX, Ubuntu 24.04). Sizes include idx2's metadata file.
- `data/gpu_idx2_v14.jsonl`: idx2 GPU at commit 58cd6cf (sweep `gpu_idx2_v14`, RTX 6000 Ada, data on the device,
  best of 5 after a warm-up, no host transfers).
- `data/gpu_cusz.jsonl`: cuSZ 0.19 (`bench/gpu/cusz_bench.cu`), same GPU and timing rules.

## Method

- BD-rate: log2(bits/value) against PSNR, averaged over 40–140 dB where both curves overlap (`rdlib.py`, the same
  method as `bench/analyze.py`).
- Speed and per-point GPU ratios: the other codec's value is interpolated (log-linear in PSNR) at each idx2 PSNR,
  without extrapolating beyond its own settings (as `bench/speedcmp.py`).

Regenerate: `python -I make_figures.py .` (matplotlib).
