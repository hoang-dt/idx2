# Progress: idx2 on the GPU (task `idx2_gpu`)

## Goal
A CUDA implementation of idx2 v1.1 that **beats cuSZ** (szcompressor/cuSZ, pSZ 0.19) in both speed and
rate-distortion on SDRBench data, **without losing rate-distortion relative to the CPU idx2 v1.1**
(branch `rd-brick-coder`). Bench GPU: marie GPU 1, RTX 6000 Ada (sm_89, 48 GB, 960 GB/s, 96 MB L2);
data resident on the GPU, timings without host<->device copies (same for cuSZ).
Branch: `gpu-codec` (off `rd-brick-coder`).

**G12 goal (2026-12-04, branch `gpu-enc3` off master):** compression faster than every cuSZ pipeline except lrz (spl,
hicr, hitp; hitp is the fastest of them: Nyx 155-170, SCALE 126-148, Hurricane 96-112 GB/s; Miranda f64: only lrz
exists) at every tolerance, losing at most 5% compression ratio at equal quality (PSNR) anywhere.

## Baseline: cuSZ 0.19 (bench/gpu/cusz_bench.cu, results/gpu_cusz.jsonl on marie)
Built with CUDA 13.1 (`-DCMAKE_DISABLE_FIND_PACKAGE_PORTABLE=ON`, submodules, CUPTI include path).
Timed: compress = process + archive on a reused context (abs error bound, range reduction not timed),
decompress = process; best of 5 after a warm-up.
| field | pipeline | compress GB/s | decompress GB/s | RD (example) |
|---|---|---|---|---|
| Nyx T (512 MB) | lrz (default) | 180-243 | 155-231 | 84.8 dB @ 1.78 bpv |
| Nyx T | spl | 97-153 | 104-147 | 90.4 dB @ 1.40 bpv |
| Nyx T | hicr (best ratio) | 64-78 | 83-94 | 90.4 dB @ 0.69 bpv |
| Nyx T | hitp | 155-170 | 111-122 | 90.4 dB @ 1.66 bpv |
| Hurricane TC (100 MB) | lrz | 113-244 | 149-200 | 84.8 dB @ 3.67 bpv |
| Hurricane TC | hicr | 52-65 | 49-78 | 85.4 dB @ 3.32 bpv |
| SCALE T (565 MB) | lrz | 118-232 | 154-204 | |
| Miranda vx (f64, 302 MB) | lrz | 262-350 | 207-234 | spl/hicr/hitp refuse f64 |

## Constraints learned
- CPU v1.1 stores each (brick, subband, bit plane) stream byte-padded with a varint size; zstd on the chunks
  saves 3-13% of its raw files, but part of that is its own (compressible) container overhead.
- nvCOMP 6 (pip `nvidia-libnvcomp-cu13`, installed in ext/nvcomp on marie) has batched GPU ANS/zstd. Source with
  nvcompdx (device API) in C:\Users\duongh\Desktop\nvcomp.
- The GPU format reorders the bits of each plane (refinement, significance depth by depth, signs) so a block
  decodes a unit with prefix sums; the raw bit count is identical to the CPU's.
- Coarsest level: its subbands share axis positions with different depths, so the per-axis weight tables
  must be per subband (chunk), not per level (that bug cost 1.3 dB on Nyx at k=8).
- A unit's plane boundaries are implied by the decoder state, so only a per-unit total size is needed.
- nvCOMP ANS defaults (64 KB chunks, 2 states/lane, 8 sub-chunks) lose ~3 points vs the byte entropy;
  1 MB chunks, 1 state, 4 sub-chunks are within ~0.5%.

## Idea tree
(status: [ ] todo, [~] in progress, [x] done, [-] rejected)
- [x] G1. Reference harness: cuSZ timing/RD, idx2-gpu harness with the same timing rules (idx2GpuBench).
- [x] G2. GPU codec v0 (same math as CPU v1.1), bit-exact with the CPU coder (idx2GpuCheck, nofmad build):
  plan from the CPU layout, lifting kernels, unit encoder/decoder, container. PSNR identical to the CPU.
- [x] G2e'. Container v2: BIC (new-codec's Teuhola/Moffat form) of exponents + bits per unit, 64-unit
  segments, top-level BIC tree of segment lengths; unit-major payload. Tables 2% of the stream at low rate
  (was 35-110%).
  - [ ] group-sequential decode (one size per group of G units): tables -1% at low rate; costs parallelism.
- [x] G3. Lossless stage: nvCOMP ANS (byte symbols) on the payload, 1 MB chunks, 1 state/lane, 4 sub-chunks.
  Beats zstd -1/-3/-9 on the same bytes. Result: smaller than CPU v1.1 (zstd) at every matched tolerance.
  - [-] split streams by class/plane depth: order-0 bit entropy models (class, plane depth below top) gain
    only +1-2 points over byte-ANS; not worth extra tables now.
  - [ ] context modeling inside the coder (would be the next RD step; costs speed).
- [~] G4. Speed (was 6-45 GB/s; v4: Nyx 28-96 / 34-108, Hurricane 15-41 / 15-45 vs cuSZ hicr 52-94):
  - [x] single-pass encoder with bounded per-unit reservations (no 670 MB scratch memset)
  - [x] bit-sliced leaves (16 per thread, masks), internal nodes on warp 0, 2 leaf segments per plane
  - [x] fused single-pass 3D level lifting: XY tile + halo in smem, Z streamed through a 16-slot ring with a
        host-built lazy schedule (validated vs whole-line lifting for N = 2..699), register lifting for interior
        tiles, 4-slice batches; inverse with the same XY-then-Z structure (not bit-exact with the CPU order)
  - [x] one-launch separable-axis transform; adaptive ANS chunk (256 KB-1 MB, 16 sub-chunks)
  - [x] float coder math when P <= 22 (FP64 is 1/64 rate on Ada)
  - [x] decoder: internal nodes on a dedicated warp reading a reversed region at the unit end (runs ahead of the
        leaves; named barrier for the leaves); refinement bits emitted once at significance
  - [x] encoder: all internal-node bits in one parallel pre-pass (one block scan)
  - [x] data centred on the mean; float transform when tol >= std 2^-15 (2^-12 for double inputs): <= 0.03 dB
  - [x] bricks of 16 along separable axes (level-0 units 16^3): +0.03-0.4% bits, decode up to +50%
  - [x] separable passes in place on 2^k lattices (Mallat order at store/load)
  - [-] 32 leaves per thread (fewer threads per unit): encoder slower, decoder same
  - [-] separate internal-node decode kernel (one warp per unit, planes in global memory): -3..-10% at low rate
  - [-] ballot-based warp scans, shared-memory copy of the internal region: no measurable change
  - [-] no separable axis on the GPU: 2x faster but +15% (Hurricane) to +100% (SCALE) bits
  - [x] XY-only levels (separable z) by a 2D tile kernel parallel over z-slices: Hurricane +20-30%, SCALE +10-17%
  - [x] 3D levels with < 256 XY tiles on the per-axis kernels: +3-8%
  - [x] statistics from a 1/16 sample (KMinMax 16x cheaper)
  - [-] warp-per-unit decoder (no block barriers, stream reordered warp-major, values written at significance):
        correct, but 146 registers / 25% occupancy and 16 dependent warp scans per plane: decode -8..-25%;
        capping registers spills (-50%). new-codec's barrier-free design relies on per-thread substreams with
        stored lengths (6% size at their low rates) - too costly here at < 0.1 bpv.
  - [-] leaf candidates always coded (one scan per plane instead of two): +0.5% bits, decode -3..-5% (A/B):
        with the run-ahead internal warp, the internal chain is the critical path, not the leaf barriers
  - [-] that plus the separate internal-node kernel: decode -3..-9% (A/B). The integrated design stays.
  - [-] tree description copied to shared memory per block: encoder -15%, decoder flat (A/B)
  - [ ] faster internal-node chain; double-precision path
  - [ ] G4a. profile (nsys/ncu): transform vs coder vs container vs ANS; host syncs.
  - [ ] G4b. f32 transform + coder everywhere possible; fewer block syncs in the coder; warp-level units.
  - [ ] G4c. fused XY tiles / Z streaming lifting; coding fused with the transform; L2 reuse.
  - [ ] G4d. remove host syncs (device-side layout), CUDA graph.
- [x] G8. Exponent-first format (v5 stream, sweep gpu_idx2_v10): each node's significance plane stored directly,
  no plane loops anywhere. Size -2..-6% vs v8 (BD vs CPU v1.1 now -1.1..-3.5%), decode 0.96-1.46x (Nyx 73-140 GB/s),
  encode 0.77-0.98x.
  - [x] study (IDX2GPU_HIST, gpu_hist.sh): d = parent plane - child plane of every coded node. Static context
        (class = height above the leaves, parent plane) entropy: 0.96-0.986 of v4's stored size; order-0 per class:
        up to 1.21 (bad). Split masks (which children are significant, joint symbol) + d of the significant
        children: another -1..-9% of the symbol bits.
  - [x] layout: per significant internal node a split-mask symbol (context class x parent-plane bucket), then d
        per significant child (context class x parent plane; implied when the parent plane is 0 or for the last
        significant child with no earlier d = 0); leaf tails raw (sign + bits below the MSB). Static 12-bit rANS
        tables in the stream (gamma-coded, masks sparse).
  - [-] per-depth global passes (count/scan/context/rANS/scatter kernels per depth): passes serialize the rANS
        chains: decode 3x slower than v4.
  - [-] one lane = one chain walking whole trees depth-first: 2000 warp instructions per step (divergence), local
        memory (kernel param address taken -> 1.2 KB stack; dynamic indexing).
  - [x] warp = 32 chains over a range of units, breadth-first: lanes take the frames (significant nodes) of one
        depth 32 at a time, one mask step then d steps (uniform code). Directory per warp: first unit + word count.
  - [x] rANS states start from 31 payload bits (bits-back style: the decoder's final states give them back): the
        flush costs ~1 bit per state instead of 32. States stored with a 4-bit length (top bit implied), varint
        directory: ~22 bytes per warp; a warp per 3600 symbols (+0.6% size) at low rates, up to 1200 warps.
  - [x] decoder: 4-16 warps per block (one table copy in shared memory, 53 KB), frames/unit info prefetched.
  - [x] reconstruction: values staged in shared memory, written in raster order (inverse leaf table); for levels made
        of parity subbands the coefficients go unit-major (dense, coalesced, empty units not written) and the inverse
        lifting fetch maps (x, y, z) -> (subband, brick, raster): KRecon 1.1 -> 0.25 ms (Nyx 1e-2), lifting 3.4 -> 2.5.
  - [x] encoder: coalesced raster gather through shared memory, per-unit symbol counts in KEncode5, histogram 4
        symbols per thread, one fewer host sync.
  - [-] empty units zero-filled on a second stream during the symbol decode: no gain (dense layout made it moot).
  - [ ] encoder: forward lifting writing the dense layout (KEncode5 gather 1 ms), fused record + rANS encode
        (cooperative launch), fewer syncs; decoder: KBfs is latency-bound at low rates (30-160 warps).
- [x] G9. Encoder speed (sweep gpu_idx2_v12; every step byte-identical unless noted): encode 1.4-1.8x, decode
  1.1-1.45x vs v10, sizes/PSNR unchanged. Nyx 75-145 / 79-179 GB/s, SCALE 40-105 / 42-118, Hurricane 38-82 / 41-85,
  Miranda 81-168 / 88-210. Faster than cuSZ hicr compression everywhere except Hurricane/SCALE at 3e-6, 1e-6 (df64).
  Tool: bench/gpu/gpu_trace.sh <field> <tol> (per-op GPU timeline of one Compress: kernels, copies, gaps).
  - [x] KMinMax grid was dim3(NB, 16) but ignored blockIdx.y: 16x redundant (306 -> 68 us on Nyx)
  - [x] KRecord: symbol recording by one block per rANS warp, 8 rounds at once with block prefixes (KBfs<false> was
        warp-serial): 665 -> 290 us. The encoder knows every plane, so rounds have no sequential dependency.
  - [x] KRansEnc: 32 steps at a time, the chunk's symbols staged in shared memory as table entries; exact
        Granlund-Montgomery reciprocal division (magic per symbol from KNormFreq): 628 -> 360 us. Still latency-bound
        (1200 warps = 8/SM); a 2-step-ahead table load made no difference.
  - [x] model on the device (KNormFreq, one warp per context, same rules as the host NormFreq); the tables are
        serialized on the host while KRansEnc runs (event); word-based bit writer. Host gap 250 -> 30 us.
  - [x] (context, symbol) packed in 16 bits = histogram key; KHist 8 symbols per 128-bit load: 107 -> 57 us.
  - [x] pinned staging + one scalar-gather kernel for the container sizes (pageable 1-element copies cost ~7 us each)
  - [x] KTopTable as one block (level sums, code lengths, block prefix): 50 + 92 -> 4 + 5 us; KSegTables a warp per
        segment (warp BIC): 24 + 45 -> 2 + 4 us; decoder top table in shared memory
  - [x] small 3D levels: XY tile kernel (strided read of the finer low pass) + one Z pass instead of extract + 3 passes
        (Nyx level 1: 0.81 -> 0.35 ms)
  - [x] steady-state Z schedule in straight-line code (interior groups: steps 0..3 at K-1..K-4, emit K-4, K-3 for one
        parity, nothing for the other): KLift3F 2.55 -> 2.24, KLift3J 2.9 -> 2.64 ms
  - [x] edge tiles: register lifting per axis (only the axis touching a line end takes TileLift): KLift3F -> 2.06,
        KLift3J -> 2.35 ms. KLift3F is issue-bound (DRAM 54%, ~800 warp instr per warp per 4-slice batch);
        a 2-batch-deep register prefetch made no difference.
  - [x] KEncode5: 4 blocks/SM (launch bounds), xy weight/address hoisted, shifts for power-of-two child counts, node
        counts from NodeBase, one scan for counts + tail bits, tails packed in shared memory: 1.39 -> 1.20 ms
  - [x] df64 (double-float) high-precision transform when FP32:FP64 > 4: the double lifting kernels were FP64-pipe
        bound (80%). Error-free ops must use __fadd_rn/__fmul_rn (FMA contraction of hi*hi + e broke two-sum: -1.2 dB).
        Needs native df64 quantization/dequantization (df64<->double conversions are FP64 ops). Byte-identical to
        double on Hurricane/SCALE/Miranda 1e-6; encode +12%, decode +24%.
  - [x] KSepAll: per-line base addresses (64-bit div/mod per element was the ALU bottleneck), shift indexing:
        Hurricane/SCALE +5..10% at every tolerance
  - [ ] more rANS warps at high symbol counts (WarpFill 2400: +0.2% size, decode +4-14%): format trade-off, not done
  - [x] rANS warps cut on a per-unit cost estimate (frames x (6 + largest d count) + symbols; fit of per-warp decoder
        cycles, R2 0.99) instead of symbols: the slowest warp had 1.7-2.3x the mean steps. Decoder blocks sized for one
        wave (a second partial wave of 8 blocks doubled the time). KBfs decode -22..-36%, KRansEnc -11..-23%, size +-0.01%.
  - [x] per-level coder (KEncode5) on a second stream, overlapping the next level's lifting: +1..5%
  - [x] decoder small levels: Z pass then XY tiles (mirror of the encoder change): Nyx decode +3..6%
  - [-] KRansEnc staging fully unrolled (all loads first): slower (+25%); 2-batch prefetch in KLift3F: no change;
        KEncode5 gather unroll 8: no change / slower for df64
  - [ ] KLift3F/J are issue-bound (Z ring in smem, 1.9x XY halo): a redesign (bigger tiles, register ring) is next;
        KLift3J fetch (CoefAt per element: two dependent loads); KEncode5<df64> occupancy (34 KB smem per block)
- [~] G10. Decode speed vs cuSZ lrz (branch gpu-dec, sweep gpu_idx2_v14; target: faster than cuSZ's fastest pipeline,
  up to ~5% ratio allowed). Decode vs v12: Nyx 93-201 (+4..+17%), Miranda 83-219 (+4..+113%), SCALE 51-179 (+20..+80%),
  Hurricane 45-106 (+9..+71%); sizes +0..1.2%, PSNR identical except the 3e-6 points (-0.2..-0.5 dB, float transform).
  Still below lrz everywhere: Miranda 85-94%, Nyx 55-87%, SCALE 30-88%, Hurricane 26-54% of lrz.
  - [x] coefficient slots in KLift3J/KLift2D (x, y part once, per-parity unit bases per brick row): KLift3J 1.9 -> 1.73 ms
        (needed launch_bounds(512, 2): 99 registers -> 1 block/SM made it slower first)
  - [x] KLift2D load/store loops per (x, y) item over the batch's slices: no per-element div/mod (SCALE dec +23% at 1e-2)
  - [x] separable z on XY levels in bands of rows through an L2-sized reused buffer: SCALE +10% (the band buffer still
        largely comes from DRAM; a persisting L2 window adds ~2%)
  - [x] decoder symbol lookup tables 7/8 bits (5/6): the linear search after the table guess was 16% of KBfs: -13%
  - [x] decoder blocks up to 32 warps: above 2272 warps a second wave doubled KBfs (Nyx 1e-6 1.79 -> 1.08 ms);
        2272 warps by default (+0.03..0.3% size, +1.2% at 1e-2)
  - [x] KRecon float path: weights at the raster write-out (no leaf positions), non-empty unit list for dense levels
  - [x] float transform down to tol >= std 2^-17 (float inputs) / 2^-14 (f64): the 3e-6 points 1.5-2x faster for
        0.2-0.5 dB (<= ~2% bits at equal PSNR); at 1e-6 the float floor costs 0.7-3.7 dB (not taken)
  - [x] per-level reconstructions on a second stream ahead of the lifting: +1..5%
  - [-] batched slot fetch (per 4-slice batch), 16x16 tiles for small 3D levels, position-parallel XY lifting,
        KLift3J tiles 32x16x8 / 32x8x4 / 64x8x4: all slower
  - [ ] what is left is structural: decode moves ~3 volumes (3D: dense write + read, output) to ~5 (separable z) through
        DRAM, and the 3D lifting kernels are issue-bound (KLift3J ~1.7 ms on Nyx vs a 0.6 ms memory floor). Beating lrz
        (one pass) needs reconstruction fused into the lifting (halo units) or a stream layout that the lifting reads
        directly; Hurricane/SCALE also need the z transform fused with the XY level-0 inverse.
- [x] G11. Encoder speed: port the decoder's G10 ideas to compression without regressing anything (branch gpu-enc2;
  A/B: bench/gpu/encab.sh, kernel breakdown: bench/gpu/etrace.sh, FP64 ops per kernel: bench/gpu/f2f.sh).
  Baseline (v14) encode time split: Nyx 1e-2 3.7 ms = KLift3F 2.0 + KEncode5 0.89 + level-1 per-axis 0.6; Nyx 1e-6
  7.6 ms adds rANS stage 3.3 ms (KRansEnc 1.2, KRecord 0.93, KHist 0.46, D2D copies 0.32, KMoveUnits 0.19); SCALE 1e-2
  5.3 ms = KLift2D 2.2 + KSepAll 1.55 + KEncode5 1.25.
  Result (sweep gpu_idx2_v15 vs v14, 36 points): encode x1.117 geomean (x1.03 .. x1.32; Nyx 85-177, SCALE 48-143,
  Hurricane 43-96, Miranda 80-194 GB/s), decode x1.003 (KLift and in-place payload help, nothing slower beyond noise:
  the interleaved A/Bs of every point are >= +3.5% encode). Sizes identical except +-8 bytes of region padding, PSNR
  identical. Compression is faster than cuSZ hicr (best ratio) at every point except Hurricane and SCALE at 1e-6 (43 and
  48 vs 52 GB/s, the double-float transform), and faster than cuSZ spl on Nyx/SCALE down to ~1e-5; cuSZ lrz (113-350)
  stays faster.
  Ideas left: KLift3F dense output (3D levels; costs registers), low-rate tail (~200 us of small kernels and 4 host
  syncs per Compress: 20% of Hurricane 1e-2), more rANS warps at low rates (format/ratio trade-off), df64 lifting
  without the multiply's renormalization (changes bytes).
  - [x] G11a. KLift3F float(Off) rematerialized per element as F2F.F32.F64 (FP64 pipe 28%, IPC 1.35 vs KLift3J 2.39):
        offset converted on the host (AddOffF) in the forward kernels. No measurable gain (KLift3F is bound by load
        latency + barriers, not FP64); kept as a cleanup. In the inverse kernels it read ~2% slower (reverted there).
  - [x] G11b. rANS encoder grid waves (decoder lesson): KRansEnc 32 KB smem per 4-warp block = 3 blocks/SM -> 2272
        warps took 1.33 waves. 16-step staging: one wave, KRansEnc -32% (Nyx 1e-6 1216 -> 825 us), encode +1.8%.
        KHist: one 32-warp block per SM made no difference: it is at the DRAM floor (96%, 315 MB of symbols at Nyx
        1e-6); run- and warp-aggregated atomics: no change / slower. KRecord: 80% DRAM (writes the symbols).
  - [x] G11c. separable z in L2-sized bands (mirror of SepAllBand): z forward of a band of rows (+ 4 halo rows each side,
        the far-end rule) into the band buffer, then KLift2D forward from it. SCALE: KLift2D 2.2 -> 1.65 ms; KSepAll
        unchanged (instruction/latency bound; under ncu the band stays in L2). Hurricane (100 MB ~ one L2): slower
        (halo rows, launches) -> bands only when the level-0 array > 3x L2 (IDX2GPU_EBANDL2X, IDX2GPU_EBANDMB).
  - [x] G11d. non-empty units only in KEncode5 (mirror of the KRecon list): per-unit max |coefficient| from the
        lifting (warp-reduced per brick row, atomicMax), KListEnc keeps the units with max x (largest subband weight
        x 1.001) >= 0.999 (1 - rounding) 2^cut, the others get empty outputs (Sizes rows by memset). Byte-identical.
        Nyx 1e-2: KEncode5 885 -> 320 us (+17% encode); candidates at level 0: Nyx 15% (1e-2) .. 100% (3e-5),
        Hurricane 57% .. 100%, SCALE 33% .. 100%, Miranda 12% (1e-2) .. 51% (1e-6). Tracking cost in KLift3F: +8.7%
        with a per-emit check -> +2.2% with the steady Z pattern inlined (pair parities known, one brick-end test per
        pair) and a separate template instance; skipped on 3D-lifted levels when the previous Compress found > 90%
        of the level's units non-empty (KEncode5 counts them; IDX2GPU_UMAXGATE). tol/std does not predict the
        fraction (Miranda 51% at 2^-15.5, Hurricane 57% at 2^-4.9).
  - [x] G11e. dense unit-major coefficients (mirror of the decoder's KRecon layout) for XY levels: KLift2D forward writes
        the detail units contiguously (DDenseL[L]) and the low pass compact (Levels[L]); KEncode5 gathers with unit-major
        strides; the next level reads the compact low pass. Byte-identical. SCALE 1e-4 6.08 -> 5.74 ms, 1e-6 +3%,
        Hurricane 1e-4 +3%. Not done for KLift3F (3D levels): per-emit dense addressing + registers (the decoder's slots
        needed launch_bounds(512, 2) and spilled) would likely cost what KEncode5 gains (~10%).
  - [x] KEncode5 max |v| of a unit reduced in float (exact) with one barrier: -0.5% (noise), byte-identical, kept.
  - [-] KLift3F prefetch: 54% of its stall samples are on the input loads (the offset add right after each load waits
        for DRAM at the prefetch). Deferring the add to the tile store: KLift3F 2.0 -> 2.4 ms (under the 64-register cap
        the compiler then sinks the loads to their use: no prefetch at all). Reverted.
  - [-] KSepAll with a warp per line in registers (lane l: positions 4l..4l+3, lattice neighbours by shuffles, end
        extensions by broadcasts; bit-identical once a block barrier was added before the store): 1.6x slower (SCALE
        1e-2 KSepAll 1.82 -> 2.85 ms): per step a warp pays the shuffles/broadcasts for one line, the shared-memory
        version spreads each step over 32 lines. Its mere presence also slowed the shared-memory path (1.55 -> 1.82
        ms, codegen). Reverted.
  - [-] df64 lifting: already FMA-based (~30 FP32 ops per step, compute-bound: KLift2D<df64> IPC 2.45); skipping the
        mul's renormalization would save ~10% but change the bytes. Not done.
  - [-] KLift3F X/Y register lifting with two lanes per line (segments [0, W/2+4) and [W/2-4, W), same operations per
        kept position; the X phase uses 96 of 512 threads, ~20% of the stall samples are barriers): registers 64 -> 98-128
        (one block/SM) or spills when capped (280-312 B stack): Nyx KLift3F 2.0 -> 2.3-2.8 ms. Reverted.
  - [-] KRansEncP step loop unrolled 4: no change (the low-rate cost is the slowest chain's latency, few warps).
  - [x] KEncode5<df64>: magnitudes quantized in the gather (32 bits + sign bits by leaf, clamped to the top plane later)
        instead of 8-byte values in shared memory: 4 blocks/SM instead of 2. Byte-identical. SCALE 1e-6 KEncode5 3.5 ->
        2.34 ms (encode 13.0 -> 11.8 ms), Hurricane 0.73 -> 0.55, Miranda 0.49 -> 0.41 ms.
  - [x] KRansEncP: software-pipelined loads (the next chunk's contexts in registers, the masks of the one after it in
        flight while the current chunk is encoded; only the L2 table lookups wait): KRansEnc -15% (Nyx 1e-6 821 -> 699
        us, SCALE 1e-4 340 -> 289), 74 registers (one wave still fits). 8-step chunks: slower (756 us).
  - [x] G11f. container: stored tails moved in place right after the tables (layout: tables, tails, model, symbols; the
        header has every offset, so old streams still decode); word-wise move (KUnitEnds zeroes each unit's end words,
        interior words stored). No 90 MB D2D copy / memset at high rates (Nyx 1e-6 6.97 -> 6.69 ms); sizes +-8 bytes
        (padding). KMoveUnits2 is at the DRAM floor (190 us for 90 MB). Decoder: reads the stored tails in place
        (GetRun2 over carried + stored words) instead of copying them behind the carried bytes. IDX2GPU_INPLACE=0:
        old path.
  - [x] G11g. KLift (per-axis kernel): 64-bit div/mod per element -> per-line bases in shared memory, the stride-1
        LiftStepShS/ScaleShS (shift indexing): Nyx encoder KLift 310 -> 201 us, decoder 378 -> 294 us, Miranda 130 -> 82 us;
        byte-identical. 16 or 32 lines per block (instead of 8) slower.
- [~] G12. Compression speed vs cuSZ spl/hicr/hitp (<= 5% ratio at equal PSNR). Targets (encode ms, v15 -> needed):
  Nyx 1e-6 6.34 -> 3.46, 1e-5 5.53 -> 3.31, 1e-4 4.36 -> 3.21, 1e-3 3.53 -> 3.18, 1e-2 3.03 (ok); SCALE 1e-6 11.8 -> 4.48,
  1e-5 6.61 -> 4.06, 1e-4 5.63 -> 3.95, 1e-2 3.95 -> 3.81; Hurricane 1e-6 2.37 -> 1.04, 1e-5 1.53 -> 0.94, 1e-4 1.41 ->
  0.92, 1e-2 1.04 -> 0.89. Floors (RTX 6000 Ada, D2D copy 840 GB/s r+w): Nyx level-0 lifting (r+w 1.07 GB) ~1.28 ms.
  v15 profile: Nyx 1e-6 = KLift3F 1.97 + KEncode5 1.34 + KRecord 0.93 + KRansEncP 0.70 + KHist 0.45 + rest 0.95 ms;
  SCALE 1e-2 = KLift2D 1.57 + KSepAll 1.53 + KEncode5 0.58; Hurricane 1e-6 (df64) = KLift2D 0.80 + KEncode5 0.53 +
  KSepAll 0.43 + KRecord 0.18 + KRansEncP 0.16. ncu: KLift3F DRAM 59% (long scoreboard 8.1, barrier 5.3, IPC 1.43);
  KEncode5 DRAM 75%; KRecord 80%; KHist 96%; KLift2D 53%, KSepAll 40% (latency bound).
  - [x] G12a. Float transform at 1e-6 (rd_f32hi.jsonl: forced df64 vs forced float, equal-PSNR bytes): Hurricane 3e-6
        +0.96%, 2e-6 +3.1%, 1e-6 +7.9% (float cannot reach df64's 135.4 dB: ~133.4 dB ceiling), SCALE 3e-6 +1.6%,
        1e-6 +4.6%; Nyx 0. Speed with float at 1e-6: SCALE 48 -> 76, Hurricane 42 -> 63 GB/s. The default
        (tol >= std 2^-17) already picks float at 3e-6; Hurricane 1e-6 must keep df64 -> not a lever by itself.
  - [x] G12b. Leaf-level exponents raw instead of rANS (study: KRecord instrumented, IDX2GPU_STUDY): raw costs
        ~0.3 bits per significant leaf: +3.4% (Hurricane 1e-6) .. +9.5% (Nyx 1e-4) of the file. Rejected (budget 5%).
        86% of the rANS symbols are leaf-level (class 0) d symbols and masks; ~2.17 coded bits per symbol (Nyx 1e-6).
  - [x] G12c. Symbol stage from the node planes (byte-identical, IDX2GPU_RANSV=0: old path). In KRecord's BFS order the
        frames of depth D of a rANS warp are its units' significant nodes of depth D in (unit, node) order, so no
        recorded symbols are needed: KEncode5 also counts frames per depth per unit (NFu), KScanFr places each unit in
        its warp's depth lists (scan), cub sum places the lists, KRecordV (unit-parallel, dynamic unit counter, 80 KB
        shared histogram) writes one 8-byte record per frame (Ep, class, NeedM, mask, d count, 8 x 5-bit d) + the
        histogram, KRansEncR streams a warp's records backwards (records 2 rounds and table entries 1 round ahead in
        registers; uint4 encoder table: magic, emit threshold, cum, 4096 - f | shifts; branch-free step).
        Nyx 1e-6: 2.08 ms (KRecord + KHist + KRansEncP) -> 1.03 (KRecordV 0.42 + KRansEncR 0.58 + scans 0.03);
        Nyx 1e-4 0.49 -> 0.39; SCALE 1e-4 0.81 -> 0.57. Encode Nyx 1e-6 6.34 -> 5.35 ms.
        Dead ends on the way: regenerating the frames inside the rANS kernel (KRansEncV: serial unit walks, 0.97 ms)
        and a chain-warp histogram kernel (KHistV: 4.5 ms on SCALE 1e-4: warps owning thousands of near-empty units
        walked them one dependent load at a time); frame counts by lane = unit (serial 16-byte loads per lane: 392 us
        on SCALE) or by warp per unit (434 us): counting moved into KEncode5.
  - [ ] G12d. KRansEncR (Nyx 1e-6 0.58 ms, ~17 warps/SM, issue/latency bound ~50 SASS per step): smem word staging,
        fewer per-round instructions.
  - [~] G12e. Transform kernels at the DRAM floor: KLift3F (Nyx 2.0 vs ~1.3 ms), KLift2D (even with no lifting it
        takes 1.67 ms for Nyx-size data: load -> sync -> compute -> store per short block, no overlap) and KSepAll +
        KLift2D bands on SCALE (3.1 ms for 2 x 565 MB of DRAM traffic; 84 short launches).
        KLift2D executes ~134 instructions per output (divisions, 64-bit addressing, dense-layout and UMax math spread
        over every line; the lifting itself ~10%); KSepAll ~215 per sample (index math, 20 barriers per block).
    - [x] KLift2DW (XY levels, float, byte-identical; IDX2GPU_L2DW=0: old): a block = 120-column strip x 32-row tile of
          one slice; window rows of 128 (one 16-byte load per lane), X lifted by a warp per row in registers (shuffles),
          Y by a thread per column (40 values in registers), stores by warp rows (two 8-byte stores per lane: even x ->
          one subband, odd x -> the other), UMax in 4 registers per lane flushed per brick row. Windows at a line end
          are aligned to it so the polynomial extensions read fixed lanes / registers. 8.1M instructions per band launch
          (KLift2D: 16.3M); SCALE bands 1.43 -> 1.31 ms. Still load-latency bound (30% occupancy: 20 KB of window per
          4 warps). First version (stores fully unrolled over the 40 rows) thrashed the instruction cache (1.89 ms).
    - [x] Bands double-buffered on two streams (SBand: the z transform of band b + 1 overlaps the XY lifting of band
          b; IDX2GPU_BAND2=0: one stream): both kernels slow down ~20% when overlapped (SM issue shared), net -0.15 ms.
          Larger bands (EBANDMB 60/80, 19-21 bands): no gain.
    - [-] KLift2D forward with cp.async double buffering (persistent over z-batches): one block/SM with 4-slice
          buffers (2.96 ms) or 2-slice batches (2.35 ms; +60% instructions: per-batch overhead doubles). Loads hidden,
          but barrier/instruction bound.
    - [-] Batching KLift2D's / KSepAll's loads before their shared stores: no change (the compiler already did).
    - [-] KSepAll alternatives: a thread per line in shared memory (no barriers; 8 warps/SM: 2.23 ms vs 1.5), the
          line in registers fully unrolled (199 registers, 8 warps/SM: 2.66 ms). Occupancy wins over instructions here.
    - [-] KLift2DW with 16-row tiles (12 KB windows, 2x blocks/SM): slower (1.58 vs 1.32 ms; Y halo 1.5x).
    - [-] KLift3F interior X/Y lifting by warps (rows of 40: 2 samples per lane; columns of 24: a lane per sample):
          2.63 vs 2.02 ms (more instructions in total: 20 lanes x 2 samples per warp-instruction vs a thread per line).
          KLift3F is issue-bound as much as latency-bound.
    - [x] KLift3F in z chunks (IDX2GPU_ZCHUNK, default 96 then 64, 32): ncu showed 1.80 waves of whole-line blocks
          (2 blocks/SM x 142 = 284 slots for 512 tiles; SMs active 74% of the kernel); Miranda 288 tiles = 1.01 waves.
          A block lifts outputs [Z0, Z1) from inputs [Z0 - 8, Z1 + 5) in the steady range (outputs at >= Z0 depend on
          samples >= Z0 - 5 only: bit-identical), UMax flushes and stores suppressed outside the chunk. KLift3F Nyx
          2.15 -> 1.68 ms, Miranda 1.18 -> 0.78 ms; encode Nyx +9-10%, Miranda +15-31%.
    - [x] KLift3F prefetch raw (sizeof(Ti) == sizeof(Real)), centring at the shared-memory store a batch later (the
          offset add right after the load made the warp wait for DRAM there: 50% of stall samples): 1.68 -> 1.63 ms,
          encode Nyx +1.4-5%. The stalls are now barriers: the XY phase runs 96 (X) / 128 (Y) of 512 threads.
    - [x] KLift3F cost split (IDX2GPU_LIFTAXES timing): z only (no halos) 1.24 ms = the DRAM floor for r+w; X + Z
          1.28, Y + Z 1.25, X + Y + Z 1.62: the XY halos (40 x 24 window per 32 x 16 tile) and their lifting cost ~0.38 ms.
    - [-] KLift3F XY lifting split into segments of 8 outputs (16 samples with halos per thread, 384 / 256 threads
          instead of 96 / 128, reads before writes): 1.67 vs 1.65 ms (2 more barriers, 2x the lifting work, 24 bytes of
          stack at 64 registers; 100 registers without the cap).
    - [-] Coder stream at the lowest priority (transform blocks dispatched first): no change (GPU saturated).
    - [-] Z ring of 8 (for 8-slice batches at 2 blocks/SM): zsched_test.py fails for every N >= 9 (position 0 held for
          the left extension, plus the steady lag).
    - [-] KSepAll forward by warps in registers (lane: 4 consecutive samples, every pass with shuffles, polynomial
          extensions by broadcast shuffles; byte-identical): 1.74 -> 2.89 ms (1 line per warp at a time), 2.91 (4
          lines interleaved, 92 registers), 3.17 (2 lines, capped at 40 registers). The coarse passes keep all 32
          lanes busy for a few positions and each step needs up to 6 broadcast shuffles: more instructions than the
          shared-memory steps (6.7 warp instructions per sample).
    - [-] KLift3F next batch by cp.async straight into the tile (issued after the X/Y lifting has read it, centring
          as a pass over the thread's own samples): 2.39 ms (UMax instance) / unchanged (other); 16 bytes of stack.
          54% of KLift3F's stall samples are on the register prefetch's offset add (it waits for DRAM right there).
  - [ ] G12f. KEncode5 (Nyx 1.26-1.34 ms, DRAM 75%: reads 554 MB; 37% of stalls on the coefficient gather): fuse with
        the lifting or narrower input. Fusion is blocked by the unit shape (a 3D level-0 unit is a parity class of a
        32^3 brick: needs the whole brick; a SCALE XY unit spans 32 z-slices).
    - [x] Study: KEncode5 with its input wrapped to an L2-sized window (debug knob) is barely faster (SCALE 1.57 -> 1.52
          ms): not DRAM-bound, so fusing through L2 buys little. Gather-only (return after the gather): Nyx 0.80 ms
          (strided level array: x stride 2), SCALE 0.41 ms (unit-major dense). ~160 instructions per leaf, IPC 1.9.
    - [x] Gather with every load of the thread issued first (16 floats + packed Inv): Nyx KEncode5 1.30 -> 1.23 ms.
    - [x] 3D levels unit-major (KLift3F DN instance: Store() by z parity into DnW, the low pass compact in z pairs;
          IDX2GPU_EDENSE3=0: old): Nyx KEncode5 L0 1.05 -> 0.93 ms (DRAM 75%, IPC 2.57), level 1 now KLift2DW from the
          compact low pass (KLift2D 280 -> 142 us). Encode Nyx +3-5.5%. Bytes identical.
  - [x] G12g. Fixed costs per Compress (Hurricane 1e-2 was 1137 us of which ~200 us GPU idle: KMinMax round trip, 4 host
        syncs, ~30 tiny kernels at ~4 us of host launch each). Same bytes throughout:
        - pinned uploads (warp offsets, model, header); the model tables written through a 64-bit accumulator (the
          bit_writer took 60-85 us per Compress, on the critical path when the rANS pass is short): 28-38 us;
        - KTailModel: the end of Compress on the device (segment offsets, model region, header sizes; KRansGather
          reads the symbol offset on the device and zeroes its own segment): no wait for the rANS pass;
        - the KMinMax partials in one pinned read, the encoder's resets enqueued before it (transform starts at 53 us
          instead of 71); KRecordV, KNormFreq and the model read enqueued before the container scalars are waited for.
        Hurricane 1e-2 Compress 1137 -> ~1020 us. IDX2GPU_DEVTAIL=0, IDX2GPU_PREREC=0: previous paths.
        Left: ~30 tiny kernels in the tail (~110 us: 4 cub scans + KPassTot x2, table passes, KUnitEnds/KMoveUnits2...).
  - [x] G12h. Per-band level-0 coding (separable-z fields): KListBand + KEncode5 for a band's brick rows on SEnc right
        after its XY lifting (units, maxima complete; coefficients in L2). The GPU is already saturated in the band
        phase: SCALE +3% at 1e-2, neutral at 1e-4, df64 -3.8% (float only; IDX2GPU_BANDENC=0: level-wide).
        Hurricane with bands (IDX2GPU_EBANDL2X=0) still loses (1.5-4%) even with per-band coding.
  - [x] G12i. Tail (Hurricane 1e-4: ~136 us from the last KEncode5, ~11%): the host launches at ~3.5-4 us per call
        while the GPU runs each tiny op in 1-2 us, so runs of tiny ops are host-bound, and every small D2H/H2D copy in
        the stream leaves the GPU idle 3-8 us. Same bytes throughout:
        - KSegCount + KTailTop (one block) + KUnitOffsets replace KUnitTotals, KSegTablesW, KTopTable, 4 cub scans, 2
          KPassTot, KScalars (IDX2GPU_TAILF=0: old);
        - KTables: the frequency tables serialized on the device in the host writer's format (one block, warp per
          context, block scan, atomicOr of LSB-first Gamma codes), on SEnc; no model read back, no host wait
          (IDX2GPU_DEVTAB=0: host);
        - the container scalars and the final sizes written by the kernels into mapped pinned memory (cudaMallocHost
          memory is device-accessible with UVA): no small copies;
        - KMinMax with 4 loads in flight (no change: not loop-latency bound).
        Hurricane encode +2-5%, SCALE 1e-2 +4%, Nyx +1-2%.
  - [x] G12j. KSepAll 32-line path (LiftStepSh32 / ScaleSh32: a thread keeps line = lane and positions warp + 8 j,
        pointer steps, peeled line ends; Mallat order from a 256-entry table): 31.7M -> 22.5M instructions per SCALE
        band, 52 -> 46 us; SCALE encode +5.5%, decode +6-9.5%; Hurricane decode +3.5% (its KSepAll is DRAM bound).
        Registers 37 -> 48 (5 blocks/SM); capping at 6 blocks/SM spills (-1.5%).
  - [x] G12k. Startup and tail folding: statistics from a 1/64 sample (KMinMax 2x faster on Nyx; streams differ by
        ~0.001%, same PSNR; +0.5%); KReset (6 memsets) before KMinMax and one statistics read; KRecordV's depth-major
        frame offsets computed by the fused tail (cub scan + memset gone): +0.5%. Dead ends: KMinMax partials into
        mapped pinned memory (1024 blocks of PCIe writes delay the kernel's completion: -1.5..-3% on Hurricane; small
        single-block writes such as the scalars are fine); KEncode5 unit geometry by one thread per block (-1.7%:
        the extra barrier and thread 0's serial latency); KLift3F with 8-slice batches (1 block/SM, spills: 2.02 vs
        1.62 ms); bands on Hurricane after the KSepAll speed-up (band kernels reach ~420 GB/s: latency bound).
  - Checkpoint g12c (sweep gpu_idx2_g12c, bytes identical to v15): encode vs v15 geomean 1.239, vs g12a 1.134. Best
    non-lrz cuSZ beaten: Nyx 1e-2 .. 1e-3, SCALE 1e-2 .. 3e-3 (1e-3: 146.0 vs 146.6). Factor still needed: Nyx 3e-4
    1.04, 1e-4 1.11, 3e-5 1.16, 1e-5 1.25, 3e-6 1.30, 1e-6 1.32; SCALE 3e-4 1.10 .. 3e-6 1.33, 1e-6 2.55; Hurricane
    1e-2 1.08, 3e-3 1.18 .. 3e-6 1.36, 1e-6 2.01.
  - Checkpoint (sweep gpu_idx2_g12b, bytes identical): encode vs g12a geomean 1.106; Nyx 207.7 / 191.4 / 179.3 /
    160.9 / 149.7 / 142.1 / 128.8 / 122.2 / 117.4 GB/s (1e-2 .. 1e-6; hitp beaten up to 1e-3), SCALE 160.1 / 145.6 /
    138.5 / 125.3 / 113.2 / 109.2 / 101.9 / 97.5 / 50.2 (beaten at 1e-2), Hurricane 100.0 / 91.6 / 87.5 / 84.3 / 79.7
    / 77.1 / 75.3 / 74.0 / 46.9 (factor still needed 1.12 .. 1.41, 2.05 at 1e-6), Miranda 254 .. 101.
  - Checkpoint (sweep gpu_idx2_g12a, bytes identical to v15 at all 36 points), encode GB/s v15 -> now (best non-lrz
    cuSZ, factor still needed): Nyx 1e-2 177 -> 178 (170, ok), 1e-3 152 -> 153 (169, 1.10), 1e-4 123 -> 128 (167,
    1.30), 1e-5 97 -> 113 (162, 1.43), 1e-6 85 -> 105 (155, 1.48); SCALE 1e-2 143 -> 155 (148, ok), 1e-3 124 -> 133 (147,
    1.10), 1e-4 100 -> 112 (143, 1.29), 1e-5 85 -> 101 (139, 1.38), 1e-6 48 -> 50 (126, 2.51); Hurricane 1e-2 96 -> 99
    (112, 1.14), 1e-4 71 -> 79 (109, 1.38), 1e-5 65 -> 75 (106, 1.42), 1e-6 43 -> 47 (96, 2.03); Miranda 80-194 ->
    87-199 (only lrz exists for f64).
  - [x] G12l. KRecordV per-warp queue of a depth's significant nodes, framed 32 at a time (Nyx 1e-4 233 -> 207 us;
        unchanged at 1e-6: the dependent plane and child loads dominate; end to end within noise).
  - Checkpoint g12d (sweep gpu_idx2_g12d; streams within +-0.01% of v15 after the 1/64 statistics sample): encode
    vs v15 geomean 1.262 (vs g12c 1.018). Encode GB/s (best non-lrz cuSZ, factor still needed): Nyx 215.5 / 196.7 /
    184.1 beat hitp at 1e-2 .. 1e-3, 3e-4 163.6 (1.03), 1e-4 153.2 (1.09), 3e-5 146.0 (1.13), 1e-5 131.5 (1.23), 3e-6
    123.4 (1.29), 1e-6 117.7 (1.32); SCALE 171.2 / 156.8 / 147.7 beat 1e-2 .. 1e-3, 3e-4 133.5 (1.09), 1e-4 120.6
    (1.19), 3e-5 115.7 (1.22), 1e-5 107.9 (1.29), 3e-6 102.7 (1.31), 1e-6 50.4 (2.51); Hurricane 1e-2 104.2 (1.08),
    3e-3 95.5 (1.18), 1e-3 89.7 (1.24), 3e-4 87.9 (1.26), 1e-4 83.7 (1.31), 3e-5 .. 3e-6 (1.35), 1e-6 48.3 (1.99);
    Miranda 274.5 .. 100.2 (only lrz exists for f64).
  - [x] G12m. KLift3F restructure (byte-identical throughout):
    - [-] Z window in registers for steady batches (5 carried values + the batch; the shared ring only for the table-
          driven line ends): neutral to -0.8% (the Z phase is not on the critical path). Removed.
    - [-] cp.async input in 3 stages (two batches in flight per block, 4-byte copies; the Z ring per thread in local
          memory for the ends, the shared ring gone): 1735 vs 1689 us. Removed.
    - [x] Cost split (IDX2GPU_L3SKIP=3: halos loaded, X/Y lifting skipped): 1.53-1.61 ms vs 1.65; the old "z only"
          floor (LIFTAXES=4, 1.13-1.27 ms) writes only 298 MB (its debug stores alias): not a floor. ncu: full 1.60 ms
          at 79% of DRAM peak (576 MB read, 497 MB written), SKIP=3 1.475 ms at 86%; ~1.41 ms is the floor for
          1.07 GB at 90%. KLift3F is within ~15% of the DRAM floor; the X/Y lifting costs ~0.12 ms.
    - [x] Window rows as float4 (V4 instance: x contiguous, rows 16-byte aligned; IDX2GPU_L3V4=0: scalar): 1697 ->
          1650 us; encode Nyx +3.5% at 1e-2 / 1e-3, Miranda +2% (1e-6: launch bounds kept at 1 block for 8-byte Real).
    - [-] Slab coding of 3D levels (IDX2GPU_SLAB=<slices>, off by default): KLift3F per slab, then KListBand (now a
          y x z box of brick rows) + KEncode5 of the slab's units on SEnc reading L2: neutral at 1e-4 .. 1e-6, -15% at
          1e-2 (each slab launch runs 1.8 waves; 13 warm-up slices per chunk). KLift3F's 2 blocks/SM fill the register
          file, so KEncode5 blocks cannot co-reside: the kernels only time-share the SMs.
  - Nyx 1e-6 timeline after the transform and KEncode5 (4.6 ms total): KRecordV 433 us, KMoveUnits2 189 (DRAM bound),
    KRansEncR 583 (latency bound), KTables 87 (SEnc), KRansGather 75: the coding stage is 1.36 ms, serial.
  - [x] G12n. Coding stage and small levels (byte-identical throughout):
    - [x] Nyx's 256^3 level 1 through KLift3F (z chunks) instead of XY tiles + Z per axis: encoder small-level threshold
          256 -> 100 tiles (IDX2GPU_SMALL; the decoder keeps 256, IDX2GPU_SMALLD: its KLift3I path lost 2-5%): Nyx
          encode +2-4%, Miranda (72 tiles) unchanged.
    - [x] KMoveUnits2 split: the carried words (part 1, read by KRansEncR) on S, the stored words (part 2) on a side
          stream in a small persistent grid (4 blocks/SM, IDX2GPU_MOVEBLK) beside KChains + KRansEncR (IDX2GPU_MOVEOVL=0:
          on S). First tries: beside KRecordV (it fills the register file: no co-residence) and a full-size grid (its
          4096 blocks were dispatched before KRansEncR's). KRansEncR slows 584 -> 680 us while sharing DRAM: +0.5-1%.
    - [-] More rANS chains (WARPFILL 4544 / 9088): +2% at Nyx 1e-6, -1..-2% elsewhere (+52 KB per 2272 chains).
    - [x] KEncode5 phase costs (IDX2GPU_E5STOP=k returns after phase k; timing only): Nyx 1e-4 gather 738 us of 1071,
          quantize +21, tree +13, node planes +163, counts +83, tails +53; Nyx 1e-6 tails +172. SCALE (level-wide,
          IDX2GPU_BANDENC=0) 1425 us: gather 794, planes +133, counts +264. Partial units (forced full, -1): -8..-10%;
          the FP64 quantize path (P > 22, forced float -2): no change. SCALE's in-band KEncode5 (2.5 ms) is inflated by
          sharing the GPU with the band transforms. IDX2GPU_PLANDUMP prints the chunks and trees.
    - [-] Records staged by KEncode5 (frame records at their unit-local rank from one packed per-depth scan; node
          planes not written) + KScatterRec (copy to the depth-major lists + histogram) instead of KRecordV: bytes
          identical, but KScatterRec 161 / 431 us vs KRecordV 204 / 431 (Nyx 1e-4 / 1e-6: KRecordV's time is the per-unit
          chain of dependent loads, not the frame derivation; the histogram atomics are ~45 us) and KEncode5 +95..+260 us
          (the extra pass and register pressure). Reverted.
  - [-] G12o. More KEncode5 / coding / transform attempts (all byte-identical, none faster; source left at fccfe9f):
        KEncode5 at 3 blocks/SM (79 regs, -2..-5%) or 5 (48 regs, 112 B of spills, -3..-7%): 4 stays; leaf planes
        recomputed from the magnitudes (31 - clz(M), no 16-register array): neutral; tails packed through a 64-bit
        accumulator (whole words stored, only the 2 end words ORed): neutral; the coder stream at the highest priority
        (with or without slabs): Nyx -4%; Hurricane bands re-tested after G12j (EBANDL2X=0, 10/20/40 MB): -2..-5%.
        Profiles: KRecordV at Nyx 1e-6 is 74% DRAM + IPC 2.65 (~250 MB of planes in, records out): near its floor.
        Hurricane's level-0 z pass (KSepAll 262 us) and XY pass (KLift2DW 243 us) move ~200 MB each at ~800 GB/s; the
        GPU is busy end to end (kernel time ~1240 us in a 1180 us Compress).
  - Checkpoint g12e (sweep gpu_idx2_g12e, bytes identical to g12d): encode vs g12d geomean 1.017. Nyx 232.2 / 211.1 /
    198.2 / 176.4 beat hitp at 1e-2 .. 3e-4 (was 1e-3), 1e-4 157.4 (factor still needed 1.06), 3e-5 150.2 (1.10), 1e-5
    134.7 (1.20), 3e-6 127.6 (1.25), 1e-6 122.3 (1.27); SCALE 172.1 / 156.1 / 147.1 beat 1e-2 .. 1e-3, 3e-4 1.09 ..
    3e-6 1.32, 1e-6 2.50; Hurricane 1.08 (1e-2) .. 1.35, 1e-6 1.97; Miranda 279.4 .. 105.9.
  - PR sweep (2026-12-05, bench/gpu/prsession.sh; results/gpr/session.log, gpu_idx2_pr3 / gpu_cusz_pr3 /
    gpu_idx2_pr3b): gpu-enc3 f9a78d9 merged with master 9bfa4bc (CPU v1.2; tree 03a161a, built from git archive in
    srcgm, gpu-enc3 alone in srcge3): streams byte-identical to gpu-enc3's (streq, 4 fields x 5 tols) and to g12e (36
    points). idx2 and cuSZ in one session (SM clock 2535 MHz throughout): idx2 sweep 1 vs 2 enc 0.98-1.01, dec
    0.95-1.05; vs g12e 0.99 geomean; cuSZ vs its Nov 26 sweep 0.99 (hicr / hitp sizes vary <= 0.07% run to run).
    vs v15: compress x1.275 geomean (x1.06 .. x1.48), decompress x1.02; bytes within +-0.009%, PSNR within 0.08 dB
    (the 1/64 statistics sample moves the centre: float-transform points at 3e-6). Per idx2 point vs cuSZ (median,
    points where idx2 is faster): compress hicr 1.98x (23/23), spl 1.17x (19/23), hitp 0.87x (7/23), lrz 0.75x (0/29);
    decompress hicr 1.54x (23/23), spl 1.11x (15/23), hitp 0.99x (11/23), lrz 0.81x (2/29). Bits cuSZ needs / idx2:
    hicr 2.42x, hitp 5.30x, spl 6.87x, lrz 12.8x (median). CPU v1.2 (master) needs 4.6-6.3% fewer bits than idx2 GPU
    (BD; GPU vs CPU v1.1: -0.5..-2.8%). Figures: branch gpu-enc3-figures.
  - Open (G12): KLift3F's XY halos + lifting (~0.38 ms on Nyx over the z-only DRAM floor; segment split and 8-slice
    batches lost; a register Z ring for steady chunks would free 32 KB of shared memory per block), the band kernels
    (KSepAll / KLift2DW reach ~420 GB/s on bands: latency bound), KEncode5 (~190 instructions per leaf, IPC 2.6,
    DRAM 75% on Nyx), KRecordV's dependent loads, the 1e-6 points (df64 transform: 2-2.5x short; float at SCALE 1e-6
    costs +4.6% bytes, inside the budget, but reaches only ~76 GB/s).
- [ ] G5. Separable-axis trial on the GPU (CPU trial takes 0.05 s).
- [ ] G6. Full RD + speed comparison vs cuSZ (all pipelines) and CPU v1.1; dashboard update.
- [ ] G7. P > 31 planes per unit (error "more than 32 bit planes in a unit"). Rechecked at dd355e7: SCALE T 1e-6 works
  since the data is centred on the mean (3e943e6); the tightest rel tol that works is 3e-7 on SCALE T and Hurricane TC
  (2e-7 fails; ~142 dB), 1.5e-7 on Miranda (1e-7 fails; 154 dB), 7e-9 on Nyx (5e-9 fails; 174 dB). CPU v1.1 reaches
  176 dB (Hurricane TC) and 188 dB (Miranda). Likely fix: 64-bit magnitudes (or a second 32-plane word) for units with P > 31.

## Log
- v0 (5eda576): bit-exact; Nyx k=8 75.60 dB = CPU. Sizes table 290 KB vs payload 518 KB at low rate.
- v1 (b38d83e): BIC tables + ANS (64 KB defaults): BD vs cuSZ hicr -54..-72%, vs CPU +4-5% (BD interpolation).
- v2: ANS tuned. Matched-tolerance sizes vs CPU v1.1: Hurricane -6.4..0.0%, Nyx -21..-0.2%, SCALE -2.1..-0.3%,
  Miranda -12..-2.1%. BD vs cuSZ: lrz -83..-94%, spl -83..-89%, hicr -55..-72%, hitp -75..-85%.

- v3-v5: speed work (see G4). Bugs found: right-edge tiles need the segment to start at <= N - 12 (the
  polynomial extension reads N - 6); consecutive block scans must not share a buffer once the per-plane
  __syncthreads is gone (nondeterministic decode); the memory fence before the progress flag must be on every lane.

- v6 (sweep gpu_idx2_v6): Nyx 51-99 / 61-96 GB/s, SCALE 23-73 / 25-68, Hurricane 19-50 / 21-51, Miranda
  52-112 / 60-147 (cuSZ hicr 52-78 / 49-94). BD vs cuSZ hicr -55..-71%; matched-tolerance vs CPU -20..+1%.

- v7 (gpu_idx2_v7): Nyx 51-98 / 61-98, SCALE 27-78 / 33-79, Hurricane 24-58 / 27-66, Miranda 55-116 / 68-156 GB/s.

- v8 (gpu_idx2_v8): Nyx 53-105 / 60-98, SCALE 28-84 / 33-80, Hurricane 24-56 / 29-66, Miranda 56-119 / 66-157.

- v14 (gpu_idx2_v14, G10 decode): Nyx 75-148 / 93-201, SCALE 40-108 / 51-179, Hurricane 38-89 / 45-106, Miranda 81-168 / 83-219.

- v15 (gpu_idx2_v15, G11 encode): Nyx 85-177 / 96-208, SCALE 48-143 / 50-175, Hurricane 43-96 / 45-104, Miranda 80-194 / 79-225.
  vs cuSZ hicr compression (52-78): faster everywhere except Hurricane 1e-6 (43 vs 52) and SCALE 1e-6 (48 vs 52).

- v12 (gpu_idx2_v12, G9): Nyx 75-145 / 79-179, SCALE 40-105 / 42-118, Hurricane 38-82 / 41-85, Miranda 81-168 / 88-210.

- v10 (gpu_idx2_v10, v5 stream): Nyx 49-99 / 73-140, SCALE 28-79 / 32-99, Hurricane 22-45 / 29-70, Miranda
  51-105 / 65-175 GB/s; BD vs CPU v1.1 -1.1..-3.5%, vs cuSZ hicr -56..-73%.

## Summary (kept up to date)
GPU idx2 v1.1 (branch gpu-codec): same transform and quantizer as the CPU version. Stream v5: per-unit exponent tables
(BIC), each tree node's significance plane coded directly (split masks + plane deltas, static-context rANS, 32 chains per
warp decoded breadth-first), raw leaf tails. Rate-distortion: 1-3.5% fewer bits than the CPU v1.1 files (BD), 56-94%
fewer than every cuSZ pipeline. Speed (RTX 6000 Ada), compress / decompress GB/s (v15): Nyx 85-177 / 96-208, SCALE 48-143 /
50-175, Hurricane 43-96 / 45-104, Miranda 80-194 / 79-225 (cuSZ lrz 113-350 / 150-234: still faster) (cuSZ hicr 52-78 / 49-94).
G12 (gpu-enc3, checkpoint g12e): compress +28% geomean over v15 (Nyx 122-232, SCALE 51-172, Hurricane 49-105,
Miranda 106-279 GB/s): faster than every non-lrz cuSZ pipeline on Nyx at 1e-2 .. 3e-4 and SCALE at 1e-2 .. 1e-3;
1.06-1.32x short elsewhere at 1e-4 .. 3e-6, Hurricane 1.08-1.35x, the df64 1e-6 points 2-2.5x. KLift3F is within ~15%
of its DRAM floor, KEncode5 is DRAM + issue bound, the coding stage (KRecordV, KRansEncR) is near its traffic floor:
the remaining gaps need less DRAM traffic per value (a fused transform + coder, or a cheaper format at the leaf level).
PR sweep (gpu-enc3 merged with master, idx2 and cuSZ in one session): compress x1.275 geomean over v15, decompress
x1.02; per point vs cuSZ, compress faster than hicr at 23/23, spl 19/23, hitp 7/23, lrz 0/29. The CPU v1.2 format on
master now needs 4.6-6.3% fewer bits than idx2 GPU (its significance coding and container are not on the GPU).
High-precision transform in
double-float on GPUs with slow FP64. v4 streams still decode
(IDX2GPU_V4=1 encodes them). Remaining gaps: Hurricane/SCALE at 3e-6 and 1e-6 (extended-precision transform);
the 3D lifting kernels are issue-bound.
