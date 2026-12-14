---
name: idx2-omp-wait-policy
description: How idx2 gets OMP_WAIT_POLICY=passive (the library's .preinit_array hook, Source/Core/idx2WaitPolicy.cpp), how the v7 decoder pins its threads (thread_binding), and how to check both. Use when 16-thread idx2 timings are slow or vary from run to run, when comparing codecs' thread placement (OMP_PROC_BIND), when changing OpenMP setup / the hook / idx2App's re-exec, when a program linking idx2 seems to run with the default spinning policy, or when someone wants to set an environment variable for libgomp from library code.
---

# idx2 OpenMP wait policy

Why: idx2 runs many short OpenMP regions; under libgomp's default policy (spin 300000) its 16-thread encodes and
decodes on shared marie were up to 1.7x slower than passive (depends on the load: two sessions gave progressive
off 1.3x / 1.0x, on 1.7x / 1.35x) and a repeated run could take 4-6x longer.

How it is set (static ELF builds of idx2Core, i.e. the default CMake build):
- `idx2WaitPolicy.cpp`: a `.preinit_array` function puts `OMP_WAIT_POLICY=passive` into the kernel's environment
  array, in the slot of `_` / `SHLVL` / `OLDPWD`; the first constructor of the program (priority 101, after the
  shared libraries' constructors, i.e. after libgomp read its settings) restores the slot and `setenv`s the variable.
- Executables pull the object in through `--undefined=idx2_WaitPolicyHook` (INTERFACE link option of idx2Core, for
  consumers of TYPE EXECUTABLE only): `.preinit_array` in a shared object is a link error.
- A user-set `OMP_WAIT_POLICY` (any value) wins. `env -i` (no slot to borrow), shared idx2Core, Python modules: no
  hook; idx2App still re-execs itself for `--threads > 1` when the variable is unset at main (`IDX2_NO_REEXEC=1`).

Pitfalls (glibc 2.39):
- `setenv` in a `.preinit_array` function is lost: `environ` is still NULL there and libc's own init then sets it
  to the kernel's array. A constructor is too late: libgomp's constructor (it reads `environ` once) runs before the
  program's constructors and before those of any library that depends on libgomp.
- `OMP_DISPLAY_ENV=verbose` prints `OMP_WAIT_POLICY = 'PASSIVE'` for the unset default too: check
  `GOMP_SPINCOUNT = '0'` (passive) vs `'300000'` (default) vs `'30000000000'` (active).

Check a binary: `readelf -d <exe> | grep PREINIT_ARRAY` and
`env -u OMP_WAIT_POLICY OMP_DISPLAY_ENV=verbose <exe> 2>&1 < /dev/null | grep SPINCOUNT` (expect '0').
Test project with a shared library, a module loaded by dlopen and an executable: `/home/scratch.duongh_ent/
idx2bench/hooktest` (CMake, `-DIDX2_SRC=<tree>`). Timing A/B of the hook: `bench/uni/waitpolicy_ab.sh <new idx2Bench>
<old idx2Bench> out.jsonl` + `bench/uni/waitpolicy_sum.py out.jsonl` (16 threads; new, old, old + passive; 3 rounds,
cores picked per invocation). First result: progressive on 1552 / 1187 / 1599 MB/s, off 1450 / 1476 / 1485.
- marie's clang++ cannot link C++ (no libstdc++ for it): the libomp path is untested.

## Thread binding (v7 decoder, 2026-12-10)
- With NT threads on exactly NT CPUs (taskset, as the benchmarks run), passive threads woken for a region are often
  stacked two on a CPU until the scheduler moves one: a 16-thread warp phase's per-thread busy time x1.2..1.5, some
  threads up to ms late (IDX2V7_TL=1 prints per region: wall, wake-up delays, busy, tail, idle). Spinning is worse
  (GOMP_SPINCOUNT 300000: x1.2..2.3). OMP_PROC_BIND=close / spread (passive): 16-thread decodes x0.68..0.90, spread
  of rounds ~2% instead of +-20% (homer, one/envmulti.sh).
- SZx gains as much from OMP_PROC_BIND=close (Hurricane 15 -> 10.3 ms, Nyx 52-66 -> 41-49, SCALE 56-87 -> 53):
  compare codecs under the same binding.
- idx2V7Codec.cpp thread_binding: each decoder thread pinned to one CPU of the process's mask (distinct physical cores
  first, sysfs core_id / package id; the plan cached per mask and thread count), the masks restored at the end of the
  decode. Off when OMP_PROC_BIND / OMP_PLACES / GOMP_CPU_AFFINITY is set (no idx2 switch: the library takes no
  behaviour env variables), or the mask has fewer CPUs than threads. Same gain as OMP_PROC_BIND=close. Whole decodes
  only: parts (DecompressPart) keep their threads as they are (two system calls per thread per call would be a large
  share of a 0.2 ms repeated part).
