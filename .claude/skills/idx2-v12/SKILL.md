---
name: idx2-v12
description: Work on the CPU idx2 v1.2 format (compact container, joint Huffman-coded significance masks with a built-in default model, centered f32 transform) - build/test/measure on marie, retrain the default significance model, check bit-plane progressive / region / parallel decoding and v1.1 compatibility. Use when the user mentions "v1.2", "container", "model.bin", "significance coder", "sig-coder", "default model / prior", "brick groups", "f32 transform threshold", "centering", or changes idx2BrickCoder.cpp / idx2Container12.cpp / idx2Encode.cpp / idx2Decode.cpp on the CPU side.
---

# idx2 CPU v1.2 (progress_idx2_cpu12.md has the history and numbers)

Format = v1.1 coder and files, plus (all default for `--version 1 2`; `--version 1 1` still writes v1.1, byte-identical
to main):
- **Container** (idx2Container12.{h,cpp}): bit plane chunk = marker byte 1 (zstd: 0), Rice-coded bit sizes of the
  groups of `(brick-group 8)` bricks that have streams, then the brick streams bit-packed. The brick list comes from
  the exponents (a brick subband with exponent V has a stream in every plane group from its top to its cut).
  Exponent chunk = varint N + LZMA-style adaptive binary range coding.
- **Decoder brick groups**: bricks of a group are decoded in order; per-thread cursors (idx2Decode.cpp
  `group_cursor`) keep where each brick's stream ends in each plane chunk; a brick further in its group first
  decodes the earlier ones (region decoding); the parallel decoder never splits a group between tasks. The
  brick-local transform uses groups of 1.
- **Significance** (`(sig-coder 2)`, idx2BrickCoder.cpp "Joint significance coding"): per node and plane one mask
  of the candidate children, Huffman code per context (child height, Ps-B, candidates, Ps bucket). Leaf groups are
  bit-sliced (8x8 transposes) and use 64 KB compress/expand tables (pext/pdep are microcoded on Zen 2: never use
  them). Model in `<field>/model.bin` (per context: raw / default model / stored lengths).
- **Encoder** (EncodeV11Global): all levels transformed first, then masks of 1/16 of the bricks counted in two halves
  (cross validation decides stored codes vs the default model vs raw), model built, levels coded.
- **f32 transform**: data minus a sample mean (`(center-bits)` = f32 bits), f32 for float32 data down to range
  2^-16 and float64 data down to range 2^-12; `(f32-transform)` records the encoder's choice for the decoder.

## Build (marie; a separate tree from the GPU work's `src`)
`bash bench/sync.sh marie /home/scratch.duongh_ent/idx2bench/srccpu`, then in srccpu:
`cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release; cmake --build build-marie -j 24 --target idx2App` and copy
`build-marie/Source/Applications/idx2App` to `bin/idx2App-<tag>` (scripts and long runs use the snapshots).
Timing is meaningless while a sweep runs on the machine (page cache / memory bandwidth): time alone.

## Checks (run on marie, see bench/*.sh headers)
Pass binaries as absolute paths (`$S/bin/idx2App-<tag>`): ab12 / absig / v11compat `cd` into a work dir, and a
relative `bin/...` then fails as "taskset: failed to execute" (looks like DEC FAIL everywhere).
- `bench/ab12.sh <new> <main>`: v1.1 files of the new binary == main's; v1.2 vs v1.1 decodes (only meaningful
  with IDX2_CENTER=0 or at f64 points), coarse / region / 8-thread decodes, 8-thread encode == 1-thread, sizes.
- `SIGS="0 2" bench/absig.sh <bin>`: significance coders decode to the same data (all decode modes).
- `bench/v11compat.sh <new> <main>`: v1.1 files (written by main) decode identically with the new binary.
- `bench/feature_tests.sh <bin> bin/idx2App-base`: region / downsampled / progressive / 2D / v1.0 compatibility.
- `bench/sizes.sh <bin> "tag:ENV=1,ENV2=3" ...`: sizes per env variant; `bench/psnr_ab.sh`: PSNR/size/time per
  variant; `bench/abtime.sh "tag:bin:args"`: 1-thread enc/dec best of 3 (pick an idle core with pick_cores.sh).
- Unit test of the container pieces: `bench/test_container12.cpp` (see its header for the g++ line).
- Speed change that must not change bits: `bench/ident12.sh <old bin> <new bin>` (every encoded file, v1.2 + v1.1,
  1 + 8 threads) and `bench/dident12.sh <old bin> <new bin>` (decodes: full / coarse / coarser / 8 threads /
  region). Stage profiles: `IDX2_PROF=1` (encoder `prof:` + `sigprof:`, decoder `dprof:`), 1 thread, pinned.

## Knobs (env)
IDX2_SIG_CODER (0 v1.1 bit order, 1 joint raw, 2 Huffman), IDX2_SIG_SAMPLE (log2 of the brick sample, 4),
IDX2_SIG_FULL=<masks> (count all bricks if the sample projects to fewer), IDX2_SIG_NOPRIOR, IDX2_SIG_SIGNS=0
(no sign contexts), IDX2_GATHER_RASTER=0 / IDX2_SCATTER_RASTER=0 (subband gather / scatter in tree order, the
old loops; same bits), IDX2_SIG_JREF=0 (no joint first refinement symbols), IDX2_SIG_SAMPLE_CAP=<bricks>
(default 4096, 0 = no cap), IDX2_NORMS_EXACT=1 (boundary norms by the old O(N^2) loop; same values),
IDX2_SIG_DEBUG (coded/escaped/raw mask counts, model contexts / size / decoding table KB), IDX2_BRICK_GROUP, IDX2_CENTER=0, IDX2_F32_SHIFT / IDX2_F32_SHIFT64,
IDX2_SIG_STATS=<file> (v1.1-order decision statistics, bench/sig_study.py), IDX2_DUMP_STREAMS=<file>
(per-unit stream bits, bench/container_study.py).

## Retraining the default significance model (changes the format: model files record its hash)
1. `bench/sig_train.sh <bin> results/sigtrain 40-55` (count dumps of the mask + joint first refinement contexts,
   all bricks, every field except the 4 eval ones; 182 encodes, ~1 min on 16 cores).
2. `IDX2_SIG_TRAIN=results/sigtrain:results/sigprior.bin <bin>` (script file: csh mangles env prefixes in ssh);
   writes a version 4 model (JointRef) without sign codes.
3. Run `python3 -I bench/sig_prior.py <bin file> <out .cpp> "<desc>"` on marie, `cat` the .cpp back (text; drop
   the csh banner lines before the first `/*`) into Source/Core/idx2SigPrior.cpp; check the array has SigPriorSize
   bytes and starts with `IDXM`.
4. v1.2 files written with the previous default model are then refused ("written with another built-in default
   model"); measure sizes against the previous build (bench/sizes.sh) and decodes with xdec-style A/B
   (each build decodes its own files: identical data).

## Pitfalls seen
- Bit reader positions: a reader must keep advancing its pointer past the end of its buffer (zeros), else the end
  of a brick's stream is computed wrong near the end of an exactly-sized (zstd) chunk.
- Huffman length limiting by flattening all weights cost 2-5% of the mask bits; raise only the rare symbols.
- A model judged on the sample it was built from always beats the default model: judge stored codes by cross
  validation (two halves of the sample) and size the escape by Good-Turing (symbols seen once).
- The metadata S-expression parser reads floats as f32, without exponents, <= 31 characters: store exact values
  as integer bit patterns; decisions taken again from parsed tolerance/range can flip at a threshold.
- f32 safety depends on the data (Miranda density lost 1.6 dB at 2^-16 even centered): measure with psnr_ab.sh on
  several fields before moving the thresholds.
- ab12.sh "dec NO" between v1.2 and v1.1 is expected with centering (default) and at f64-transform points (the
  v1.2 decoder multiplies by reciprocal weights: last-bit differences). Decodes must be identical with
  IDX2_CENTER=0 at f32 points (k <= 12 on float32 data). v11compat.sh's "BASE DEC FAIL coarse" lines are main
  crashing (pre-existing bug), not a failure of the new binary.
- 16-thread encode: never loop over all 2 x NThreads count tables (3.6 MB each, calloc'ed): reading their
  untouched pages costs ~30k page faults (~25 ms). Use the per-context `Used` flags of sig_counts. The first
  brick of each pool thread costs ~20 ms (one-time warm-up: workspaces, mmap), paid by main too; time a phase
  twice before blaming it. `IDX2_PROF=1` prints `sigprof: count sums model write`.
- The decoder's leaf loop (DecPlaneJ) is very tight: two extra per-plane tests cost 5-7% of the decode at high
  rates. Special planes (the top plane, the joint plane) are peeled off the loop as template instantiations; keep
  new per-plane cases out of the main loop. Time decode with byte-identical files (IDX2_SIG_NOPRIOR=1 + the same
  knobs in both builds) to separate code from model effects.
- The `count` time of `sigprof` (and the first coding pass of a v1.1 encode) includes one-time setup: the
  per-level boundary norms (GetLineNorms, now O(N)) and per-thread warm-up. Time a phase twice or vary the sample
  before attributing it to counting.
- Large-data tests: stack fields along z (e.g. the 6 Nyx fields -> 512x512x3072, 3.2 GB in /tmp/idx2bench/big);
  name files `<name>-<field>-[X-Y-Z]-Float32.raw` so idx2 parses the dims.
- Old main crashed (SIGSEGV) in coarse-tolerance decodes: Dealloc(file_cache) iterated an uninitialized table
  (fixed: guarded).
- Python patch scripts through a Git Bash heredoc turn `\\n` into real newlines inside C strings: write patch
  scripts with the file tool (raw strings). `rr.sh "cmd"` wrappers break on single quotes / env prefixes / globs:
  put multi-part remote commands in a script file and run `bash <file>`.
