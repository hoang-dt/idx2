#!/bin/bash
# CPU v6: the per-plane masks (toolA with IDX2V6_DSET=0) vs symbol set D (toolB), 4 fields x 2^-4..2^-20, interleaved,
# best of (rounds x 3 reps): cpusweep.sh <toolA> <toolB> <threads> <rounds> [ks,comma] [fields,comma]
# 1 thread: pinned to the idlest core (bench/pick_cores.sh). More threads: unpinned (a pinned core list on a shared
# machine slows whole runs by a constant when another process lands on one of the cores). Summary: dabsum.py <out>.
# (U9 numbers: results/uni/u9_sweep_c8_t1.txt, 2 rounds; u9_sweep_c9_t16np.txt, 3 rounds.)
S=/home/scratch.duongh_ent/idx2bench; B=$(dirname "$0")
A=$1; X=$2; TH=$3; RD=$4
KS=$(echo ${5:-4,6,8,10,12,14,16,18,20} | tr , ' '); FL=$(echo ${6:-hurricane,miranda,nyx,scale} | tr , ' ')
if [ "$TH" = 1 ]; then read C1 C16 < <(bash $B/../pick_cores.sh 3 16 2>/dev/null | tail -1); export CPUS=$C1
else export CPUS=0-$(($(nproc) - 1)); fi
echo "cpus $CPUS"
ENVA=IDX2V6_DSET=0 bash $B/cpudab2.sh $A $X "$KS" "$FL" $TH $RD
