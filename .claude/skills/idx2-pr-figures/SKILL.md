---
name: idx2-pr-figures
description: Redo the PR comparison figures (cpu_bits, cpu_speed, cpu_rd, gpu_summary, gpu_rd, gpu_speed; light/dark) for a new idx2 commit, compare them with an earlier round, and publish them on an orphan figures branch embedded in a PR description. Use when the user says "regenerate the PR figures", "redo PR #6's figures for <commit>", "replot the comparison for v7", "publish the figures branch", or "update the PR with new figures".
---

# Redo and publish the PR comparison figures

Done for PR #6 (v6, branch `bench-comparison-figures`) and for v7 on master 0f9f8fa (branch `v7-figures`, shown in
PR #10; log `progress_idx2_figures7.md` on that branch). Method and harnesses: skill idx2-bench, `bench/README.md`.

## Pipeline on marie (~6 h, never two steps at once)
- Tree: `git archive <commit>` into `$S/srcfigN` (S = /home/scratch.duongh_ent/idx2bench). Driver:
  `Z:/idx2bench/one/fig7.sh` (copy and rename; start detached with `fig7go.sh`, status `fig7st.sh [step]` exits 0
  when the step's marker or a failure exists: poll that from Windows in a background `until ... sleep 300` loop).
- P0: move the previous `results/fig` to `results/figK` and keep its idx2 binaries as `bin/*-figK` (they are
  overwritten by the build).
- P1 `bash bench/repro.sh build build-gpu check` (~10 min, must print CHECK_OK).
- P2 idx2-only RD sweeps (~15 min, 24 cores from `pick_cores.sh 5 23`): jobs `<field> idx2 idx2-on
  $RES/fig/rd_on.jsonl $BIN/idx2App-cpu` and `... idx2-off rd_off.jsonl ... -- --progressive 0` for
  `bench.SETS["full"]`, `IDX2_BENCH_META=1 python3 -I bench/run_jobs.py`. export_csv.py's RD_SOURCES reads those
  two files; the other codecs' sweeps (final_*/full_*/ref_*) are reused.
- P3 `repro.sh gpu` (~6 min), P4 `repro.sh cpu` (~5.5 h, alone; overnight is quieter), P5 `repro.sh figures`
  -> `results/fig/out/{data,fig}`.

## Check before writing anything
- marie lacks the "Segoe UI" font (DejaVu fallback): redraw on Windows (`python -I make_figures.py <dir>` with
  `data/` copied from `results/fig/out/data`, local matplotlib 3.10); summary.json must come out identical.
- Compare with the previous round's `fig/summary.json` (old one: `git show origin/<old>-figures:fig/summary.json`):
  BD-rates per codec and mode, speed ratios, MB/s ranges, GPU ratios. Same-setting idx2 ratios new/old from the
  two `data/speed.csv` files (codec, threads, field, setting); controls: the other codecs' 1-thread MB/s should be
  within +-1-2% (geomean) of the old session, cuSZ GB/s within 1% (`data/gpu_cusz.jsonl`, best over rounds).
- RD per point: old vs new `data/rd.csv` rows of the changed mode; look at each field's lowest-rate point (fixed
  stream overhead shows there and moves BD-rates: v7 Nyx baryon_density 3x at 84 dB, BD -5.3% -> +6.0%).
- `speed_policy.json`: chosen OpenMP policy per codec and round spread (second / best) for the README.
- Titles: write `titles.json` only after the data; each title must be true of what that figure shows (cpu_speed has
  no on-vs-off row: claims about on vs off go in the text). View every PNG (light and one dark) before publishing.

## Publish
- `git worktree add --orphan -b <name>-figures ../idx2-figN` (git >= 2.42), copy `data/`, `fig/`,
  `make_figures.py`, `rdlib.py`, `titles.json`, README (findings + data + method), the progress file, `.gitignore`
  (`__pycache__/`); commit, `git push -u origin <name>-figures`.
- PR text: `<picture><source media="(prefers-color-scheme: dark)" srcset=".../dark.png"><img alt="<the finding>"
  src=".../light.png"></picture>` with `https://raw.githubusercontent.com/hoang-dt/idx2/<full commit>/fig/<fig>-light.png`
  (pin the commit, not the branch). Edit an existing description with `gh pr view N --json body -q .body` > file,
  insert the section before the "Generated with Claude Code" footer, `gh pr edit N --body-file <file>`; check
  `curl -s -o /dev/null -w "%{http_code}"` on one raw URL (200).

## Pitfalls
- GPU v7 streams are not byte-identical to CPU v7 (the GPU cuts rANS warps at unit boundaries): sizes -0.6..+1.2%,
  PSNR within 0.0004 dB. v1.2 (progressive on) GPU vs CPU: within 0.14%.
- Git Bash: `git show ref:path` needs `MSYS_NO_PATHCONV=1` (the colon path gets mangled).
