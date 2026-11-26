# Progress: idx2 lossy rate-distortion (task `idx2_rd`)

## Goal
Improve idx2's lossy compression ratio / rate-distortion (PSNR vs bits-per-value) **without regressing
encode/decode speed**, measured on SDRBench data (Miranda, Hurricane Isabel, Nyx, SCALE-LETKF, QMCPack)
on a workstation (marie: Threadripper PRO 3975WX, single core pinned, data in page cache / tmpfs).
Targets:
- RD as close as possible to (or better than) **tthresh** (rballester/tthresh @ 2dbad4e).
- RD better than **SZx** (szcompressor/SZx @ 3a0f875) **and faster** than SZx.
- Keep idx2's features: bricks, multi-resolution levels/subbands, bit-plane-progressive chunks.
- Deliverable: a Claude artifact summarizing results.

## Setup (see .claude/skills/idx2-bench)
- Source synced to `marie:/home/scratch.duongh_ent/idx2bench/src` via `bench/sync.sh` (tar over ssh).
- Data: `/home/scratch.duongh_ent/idx2bench/data`, refs built in `/home/scratch.duongh_ent/idx2bench/ext`.
- Harness: `bench/bench.py` (JSONL: bytes, bpv, PSNR, RMSE, max err, enc/dec wall s).
- Results: `/home/scratch.duongh_ent/idx2bench/results`.

## Baseline observations (Miranda velocityx, f64 384x384x256)
| codec | bpv | PSNR | enc s | dec s |
|---|---|---|---|---|
| idx2 base tol=2.75e-4 | 1.00 | 90.9 | 0.90 | 0.68 |
| tthresh p=110 | 0.79 | 118.4 | 19.0 | 4.3 |
| SZx eb=4.5e-2 | 3.61 | 53.3 | 0.32 | 0.35 |
- idx2 bit budget at ~1 bpv: bit-plane payload 88%, block exponents 9.5% (16-bit/blk, zstd), brick metadata 2.5%.
- idx2 >> SZx in RD; tthresh >> idx2 in RD (3-6x fewer bits at equal PSNR); SZx ~2-3x faster than idx2.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [ ] A. Understand the gap (transform vs coder)
  - [~] A1. Idealized model: whole-volume DWT 5/3 vs 9/7 + 0th-order entropy (bench/rd_model.py)
  - [ ] A2. Instrument idx2 encoder time breakdown (transform / quantize+zfp / bit-plane / I/O)
- [ ] B. Coefficient coder (largest share of bits)
  - [ ] B1. Drop zfp decorrelating transform on detail subbands (free, maybe faster)
  - [ ] B2. Replace per-4^3-block exponents + group testing with per-(brick,subband) exponent +
          set-partitioning (SPECK-like) bit-plane coding, emitting each bit plane into the same channels
  - [ ] B3. Sign-magnitude instead of negabinary
  - [ ] B4. Cheap entropy coding of significance/sign/refinement bits (adaptive binary range coder)
- [ ] C. Transform
  - [ ] C1. CDF 9/7 lifting in bricks (with idx2's extrapolation scheme)
  - [ ] C2. More levels (NLevels) / better default
- [ ] D. Side info: exponent coding (delta/prediction), brick metadata
- [ ] E. Speed (to pay for B/C and to beat SZx)
  - [ ] E1. Remove per-bitplane hash lookups, per-sample strided At<> in block gather
  - [ ] E2. Vectorized lifting
  - [ ] E3. Multi-threaded encode/decode over bricks

## Log

## Summary (kept up to date)
- Baseline measured; harness ready. Work in progress.
