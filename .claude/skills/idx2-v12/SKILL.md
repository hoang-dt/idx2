---
name: idx2-v12
description: Work on the CPU idx2 progressive format 1.2 (the only progressive-on format: compact container, joint Huffman-coded significance masks with a built-in default model, centered f32 transform, whole-level CDF 9/7) - build/test/measure on marie, retrain the default significance model, check bit-plane progressive / region / downsampled / multi-thread decoding. Use when the user mentions "v1.2", "progressive on", "container", "model.bin", "significance coder", "default model / prior", "brick groups", "f32 transform threshold", "centering", or changes idx2BrickCoder.cpp / idx2Container12.cpp / idx2Encode.cpp / idx2Decode.cpp on the CPU side.
---

# idx2 CPU format 1.2 (progressive on; progress_idx2_cpu12.md has the history and numbers)

The only progressive format (the cleanup after the unified PR removed v1.0 (zfp blocks), v1.1, the brick-local
transform, CDF 5/3 and sig-coders 0/1: such files are refused with "only format 1.2 ... is supported"). The metadata
still writes `(version 1 2)`, `(wavelet 1)`, `(transform-domain 1)`, `(sig-coder 2)`; the reader checks them.
- **Transform** (idx2BrickCoder.cpp): CDF 9/7 lifting of each whole level (quadratic boundary extrapolation),
  separable axes decomposed first (Mallat order); bricks only partition the coefficients.
- **Container** (idx2Container12.{h,cpp}): bit plane chunk = marker byte 1 (zstd level 1 when it saves >= 2%: 0),
  Rice-coded sizes of the brick pairs (all but the last), then from the next byte the pairs: streams 2k and 2k+1 of
  the bricks that have streams; the first written forward from the pair's start, the second bit-reversed from the
  pair's end (WritePairs12 / LocatePairs12; the last pair ends at the chunk's last bit, padding in its middle).
  Metadata `(brick-pairs 1)`; files with `(brick-group N)` (the older layout, groups decoded in order) are refused.
  The brick list comes from the exponents (a brick subband with exponent V has a stream in every plane group from
  its top to its cut). Exponent chunk = varint N + LZMA-style adaptive binary range coding.
- **Decoder**: chunk_cache.BrickPos per brick of a chunk (>= 0: forward from that bit; < 0: backward from bit ~P;
  NoStream12); any brick decodes alone (no cursors, tasks split anywhere). bit_reader backward mode (InitReadBackAt):
  only Refill's slow path knows it (End = Lo makes the inline fast path fail), so the forward hot loop is unchanged.
- **Size coder choice**: Rice decodes 2-3x faster than BIC (new-codec's binary interpolative coding, also tried with
  delta + zigzag leaves) on real pair sizes for the same bits within ~0.2% of the data: `bench/sizecoder_bench.cpp`
  (header has the g++ line; input = study dumps of the brick-offset-study branch). ReadPairSizes12 counts the unary
  ones with one ctz (2x the bit-at-a-time loop).
- **Significance** (idx2BrickCoder.cpp "Joint significance coding"): per node and plane one mask of the candidate
  children, Huffman code per context (child height, Ps-B, candidates, Ps bucket); leaf groups add joint first
  refinement symbols at Ps - 1 and (when they pay) sign symbols. Leaf groups are bit-sliced (8x8 transposes) and use
  64 KB compress/expand tables (pext/pdep are microcoded on Zen 2: never use them). Model in `<field>/model.bin`
  (version 4: per context raw / default model / stored lengths).
- **Encoder** (idx2Encode.cpp EncodeLevels): all levels transformed first, then masks of 1/16 of the bricks counted
  in two halves (cross validation decides stored codes vs the default model vs raw), model built, levels coded.
- **f32 transform**: data minus a sample mean (`(center-bits)` = f32 bits), f32 for float32 data down to range
  2^-16 and float64 data down to range 2^-12; `(f32-transform)` records the encoder's choice for the decoder.

## Build (marie; never in another session's tree)
`bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/<tree>`, then in the tree:
`cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release; cmake --build build-marie -j 24 --target idx2App` and copy
`build-marie/Source/Applications/idx2App` to `bin/idx2App-<tag>` (scripts and long runs use the snapshots).
Timing is meaningless while a sweep runs on the machine (page cache / memory bandwidth): time alone.

## Checks (run on marie, see bench/*.sh headers)
Pass binaries as absolute paths (`$S/bin/idx2App-<tag>`): the scripts `cd` into their own directory.
- Change that must not change bits: `bench/ident12.sh <old bin> <new bin>` (every written file incl. model.bin and
  the .idx2 metadata, 1 / 8 / 16 threads; env FS, KS, THS) and `bench/dident12.sh <old bin> <new bin>` (decodes:
  full / coarse / coarser / 8 and 16 threads / region / downsampled / region + coarse + threads).
- `bench/feature_tests.sh <bin> [<old bin>]`: region / downsampled / progressive / 2D; with an old binary that still
  writes them (master 27e766e), files of the removed variants must be refused.
- `bench/sizes.sh <bin> "tag:ENV=1,ENV2=3" ...`: sizes per env variant; `bench/psnr_ab.sh`: PSNR/size/time per
  variant; `bench/abtime.sh "tag:bin:args"`: 1-thread enc/dec best of 3 (pick an idle core with pick_cores.sh).
- Unit test of the container pieces (exponents, pair sizes, pair chunks read forward / backward):
  `bench/test_container12.cpp` (see its header for the g++ line).
- Brick pairs vs the older brick groups (an old build with `--brick_group`, e.g. d2def42 = /tmp/idx2bench/bin/idx2App-bg
  on marie): `bench/brickpairs.sh <new idx2App> <old idx2App> [fields] [rel tols] [old groups] [gpu]` (bytes, GPU /
  CPU decode times, every decode byte-identical to the old groups of 8, GPU-encoded files too).
- Stage profiles: `IDX2_PROF=1` (encoder `prof:` + `sigprof:`, decoder `dprof:`), 1 thread, pinned.

## Knobs (env): diagnostics and training only
No tuning knobs (constants: the model sample 1/16 of the bricks, at most 4096; Z lifting chunks of 32 KB). IDX2_PROF (stage times), IDX2_SIG_DUMP=<file> (training dumps; counts every brick) / IDX2_SIG_TRAIN (training
the default model, below).

## Retraining the default significance model (changes the format: model files record its hash)
1. `bench/sig_train.sh <bin> results/sigtrain 40-55` (count dumps of the mask + joint first refinement contexts,
   all bricks, every field except the 4 eval ones; 182 encodes, ~1 min on 16 cores).
2. `IDX2_SIG_TRAIN=results/sigtrain:results/sigprior.bin <bin>` (script file: csh mangles env prefixes in ssh);
   writes a version 4 model without sign codes.
3. Run `python3 -I bench/sig_prior.py <bin file> <out .cpp> "<desc>"` on marie, `cat` the .cpp back (text; drop
   the csh banner lines before the first `/*`) into Source/Core/idx2SigPrior.cpp; check the array has SigPriorSize
   bytes and starts with `IDXM`.
4. Files written with the previous default model are then refused ("written with another built-in default
   model"); measure sizes against the previous build (bench/sizes.sh) and decodes with xdec-style A/B
   (each build decodes its own files: identical data).

## Pitfalls seen
- A bit plane chunk's exact byte size matters (the last pair's second stream ends at its last bit): ReadChunk /
  ParallelReadChunk use ReadExactChunk (InitWrite allocates 8 more bytes; they are zeroed, not part of the chunk).
- The encoder's brick list per chunk (BrickBits, in brick order) must be exactly the bricks HasPlaneStream12 gives the
  decoder: pairs are formed by position in that list.
- Per-chunk scans over every brick add up (bricks-per-chunk 4096, one chunk per plane key: Nyx 1e-6 ~10M tests, ~2%
  of a 1-thread decode): DecompressChunk12 compares the exponents with PlaneStreamRange12's interval instead.
- A 16-thread decode of few bricks (region, coarse levels) gets slower when every brick is its own task (each thread's
  first brick pays its workspace set-up; the chunk cache lock): Decode's tasks have at least 4 bricks (with brick
  groups the group size set it; 4 beat 1 and 8 on regions). Compare 16-thread decodes interleaved on a quiet host
  (homer when marie runs sweeps); `IDX2_PROF=1` dprof stage times are summed over threads.
- Bit reader positions: a reader must keep advancing its pointer past the end of its buffer (zeros), else the end
  of a brick's stream is computed wrong near the end of an exactly-sized (zstd) chunk.
- Huffman length limiting by flattening all weights cost 2-5% of the mask bits; raise only the rare symbols.
- A model judged on the sample it was built from always beats the default model: judge stored codes by cross
  validation (two halves of the sample) and size the escape by Good-Turing (symbols seen once).
- The metadata S-expression parser reads floats as f32, without exponents, <= 31 characters: store exact values
  as integer bit patterns; decisions taken again from parsed tolerance/range can flip at a threshold.
- f32 safety depends on the data (Miranda density lost 1.6 dB at 2^-16 even centered): measure with psnr_ab.sh on
  several fields before moving the thresholds.
- 16-thread encode: never loop over all 2 x NThreads count tables (3.6 MB each, calloc'ed): reading their
  untouched pages costs ~30k page faults (~25 ms). Use the per-context `Used` flags of sig_counts. The first
  brick of each pool thread costs ~20 ms (one-time warm-up: workspaces, mmap), paid by main too; time a phase
  twice before blaming it. `IDX2_PROF=1` prints `sigprof: count sums model write`.
- The decoder's leaf loop (DecPlaneJ) is very tight: two extra per-plane tests cost 5-7% of the decode at high
  rates. Special planes (the top plane, the joint plane) are peeled off the loop as template instantiations; keep
  new per-plane cases out of the main loop. Time decode with byte-identical files to separate code from model
  effects.
- The `count` time of `sigprof` includes one-time setup: the per-level boundary norms (GetLineNorms, O(N)) and
  per-thread warm-up. Time a phase twice or vary the sample before attributing it to counting.
- Large-data tests: stack fields along z (e.g. the 6 Nyx fields -> 512x512x3072, 3.2 GB in /tmp/idx2bench/big);
  name files `<name>-<field>-[X-Y-Z]-Float32.raw` so idx2 parses the dims.
- Python patch scripts through a Git Bash heredoc turn `\\n` into real newlines inside C strings: write patch
  scripts with the file tool (raw strings). `rr.sh "cmd"` wrappers break on single quotes / env prefixes / globs:
  put multi-part remote commands in a script file and run `bash <file>`.
