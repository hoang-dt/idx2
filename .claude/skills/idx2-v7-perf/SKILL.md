---
name: idx2-v7-perf
description: Profile the idx2 v7 CPU codec (idx2V7Tool) with perf / hardware counters, or time its lifting kernels alone. Use when the user asks to "profile v7", "perf record the decoder", "why is the lifting slow", "IPC / cache misses of the encoder", or when marie says perf is unavailable.
---

# Profiling idx2 v7 on the CPU

- **marie has no usable perf** (perf_event_paranoid 4). **homer** has the same CPU (Threadripper PRO 3975WX, Zen 2)
  with perf_event_paranoid -1: profile there. Binaries built on marie (`bin/idx2V7Tool-srcfast`) run on homer as is.
- Data: homer's /tmp is separate. Stage the 4 timed fields once per boot of homer:
  `bash fast/stage_data.sh` on marie (copies to the shared scratch `idx2bench/datastage`), then
  `bash fast/homer_data.sh` on homer (copies into homer:/tmp/idx2bench/data). Host-to-host ssh does not work (no
  keys): always go through the scratch volume.
- Scripts (copies in bench/fast/, live in Z:/idx2bench/fast = /home/scratch.duongh_ent/idx2bench/fast), run through
  `ssh duongh@homer "bash -c 'true; bash /home/scratch.duongh_ent/idx2bench/fast/<script> ...'"`:
  - `hperf.sh <tool> <field> <k> <threads> record|stat [env...]`: perf record (top symbols) / stat of a `c` run
    (encode + decode, REPS=2); `hannot.sh <symbol substring> [min %]` annotates the last record.
  - `lb.sh <tool> <threads>` (GEOMS=512x512x512 ...): the lifting microbenchmark `idx2V7Tool lift nx ny nz f32 reps
    threads` (forward XY / Z, inverse XY / Z+center, ms); `lbsweep.sh <tool> <th> VAR v1 v2` per env value;
    `lbperf.sh` / `lbstat.sh` = perf record / stat of it.
- Useful Zen 2 events: cycles, instructions, ls_dc_accesses, l2_cache_accesses_from_dc_misses,
  l2_cache_misses_from_dc_misses, de_dis_dispatch_token_stalls1.{load,store}_queue_token_stall, ls_l1_d_tlb_miss.all
  (`perf list` on homer for more).
- Stage timing without perf (marie is fine): `IDX2V7_PROF=1` prints "v7 enc ms", "v7 dec ms" (per level: decode,
  then `i` = its inverse lifting), "v7 lift inv ... xy z" (new lifting), symbol / value Mcycles; `fast/run1.sh`,
  `fast/envsweep2.sh` / `envsweep3.sh <tool> <field> <k> <th> VAR v1 v2` compare env knobs.
- Pitfalls: the build has -mavx2 but not -mfma (FMA intrinsics fail to compile; keep mul + add, which also keeps
  the lifting bit-identical to idx2BrickCoder's). Power-of-two row/plane strides alias in L1: lifting windows of
  rows must stay small (the lag-1 pipeline keeps 7 rows). Software prefetch did not help the Z pass.
