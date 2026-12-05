# Figures for the gpu-enc3 PR (GPU encoder speed)

This branch only holds the benchmark figures shown in the `gpu-enc3` pull request, the data behind them and the
script that draws them. It is not meant to be merged.

| Figure | What it shows |
|---|---|
| `fig/gpu_summary-*.png` | At each idx2 GPU point: bits each cuSZ pipeline needs ÷ idx2's, and idx2 compression / decompression throughput ÷ cuSZ's, at the same PSNR |
| `fig/gpu_rd-*.png` | Rate-distortion curves of idx2 GPU, the four cuSZ pipelines and the CPU idx2 v1.2 (dashed) |
| `fig/gpu_speed-*.png` | Compression and decompression GB/s against PSNR |

Each figure has a `-light` and a `-dark` variant (the PR picks one from the reader's GitHub theme).

## Data

- `data/gpu_idx2.jsonl`: idx2 GPU (`idx2GpuBench`, stream v5), built from `gpu-enc3` (f9a78d9) merged with `master`
  (9bfa4bc), the tree the PR produces. Its GPU streams are byte-identical to `gpu-enc3`'s. 4 SDRBench fields × 9
  relative tolerances (10⁻² … 10⁻⁶ of the value range).
- `data/gpu_cusz.jsonl`: cuSZ 0.19 (`bench/gpu/cusz_bench.cu`), pipelines lrz, spl, hicr and hitp at the same relative
  error bounds. spl, hicr and hitp do not accept float64 input (Miranda: error rows). hicr and hitp sizes vary by up
  to 0.07% from run to run (same PSNR).
- `data/gpu_idx2_b.jsonl`: a second idx2 GPU sweep at the end of the session (run-to-run check; not drawn).
- Timing (both codecs, one session, RTX 6000 Ada, CUDA 13.1): data on the device, no host transfers, best of 5 after
  a warm-up.
- `data/cpu_rd.csv`: the CPU idx2 v1.2 and v1.1 points of the same fields (from the `cpu-v12` sweep, sizes with the
  `.idx2` file and `model.bin`).

## Method

- At each idx2 GPU point, the cuSZ pipeline's bits and GB/s are interpolated (log-linear in PSNR) at idx2's PSNR,
  without extrapolating beyond its own error bounds.
- BD-rate: log2(bits/value) against PSNR over the overlap within 40–140 dB (`rdlib.py`).

Regenerate: `python -I make_figures.py .` (matplotlib).
