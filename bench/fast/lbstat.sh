#!/bin/bash
# lbstat.sh <tool> <nx> <ny> <nz> [events]: perf stat of the lifting bench (1 thread) on homer
B=/home/scratch.duongh_ent/idx2bench
T=$1; NX=$2; NY=$3; NZ=$4; EV=${5:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,l2_cache_req_stat.ls_rd_blk_c,ls_dispatch.ld_st_dispatch}
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
OMP_WAIT_POLICY=passive perf stat -e $EV taskset -c $C1 $T lift $NX $NY $NZ f32 ${REPS:-3} 1 2>&1 | grep -v "^$" | tail -12
