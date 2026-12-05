#!/bin/bash
# Measurement session for PR figures on GPU 1 (RTX 6000 Ada), run alone: stream identity of two source trees, then
# idx2 / cuSZ / idx2 sweeps (the second idx2 sweep checks run-to-run drift).
# prsession.sh <tree A> <tree B = the tree to measure> <tag>   (trees under $S, each built in <tree>/build-gpu)
# -> results/gpr/session_<tag>.log, results/gpu_idx2_<tag>.jsonl, gpu_cusz_<tag>.jsonl, gpu_idx2_<tag>b.jsonl
# Build a PR's tree without touching src (it may hold another session's uncommitted work): from Windows,
#   git archive --format=tar <commit or merge tree> CMakeLists.txt Source bench | gzip | ssh ... "tar xz -C $S/<tree>"
# (git merge-tree --write-tree origin/master <branch> gives the merge's tree id), then cmake as gpu_build.sh.
S=/home/scratch.duongh_ent/idx2bench; G=$S/results/gpr; mkdir -p $G
A=$S/$1/build-gpu/Source/Cuda/idx2GpuBench; B=$S/$2/build-gpu/Source/Cuda/idx2GpuBench; N=$3
gpu() { nvidia-smi -i 1 --query-gpu=name,temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader; }
sed 's#T=/tmp/idx2bench/streq#T=/tmp/idx2bench/gpr_streq#' $S/$2/bench/gpu/streq.sh > $G/streq_$N.sh
{
date; gpu
echo "== streq (A = $1, B = $2)"
BINA=$A BINB=$B bash $G/streq_$N.sh - -
date; gpu
echo "== idx2 sweep 1"; BIN=$B bash $S/$2/bench/gpu/sweepb.sh gpu gpu_idx2_$N | head -1
date; gpu
echo "== cuSZ sweep"; bash $S/$2/bench/gpu/cusz_sweep.sh gpu_cusz_$N
date; gpu
echo "== idx2 sweep 2"; BIN=$B bash $S/$2/bench/gpu/sweepb.sh gpu gpu_idx2_${N}b | head -1
date; gpu
echo SESSION_DONE
} > $G/session_$N.log 2>&1
