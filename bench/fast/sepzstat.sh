#!/bin/bash
# sepzstat.sh <tool> <geom> <phase 1|2> ENV=v,...: perf stat of the sepz microbenchmark (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; G=$2; PH=$3; S=${4:-X=0}
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
env ${S//,/ } LB_PHASE=$PH perf stat -e cycles,instructions,ls_dc_accesses,l2_cache_accesses_from_dc_misses,l2_cache_misses_from_dc_misses,ls_l1_d_tlb_miss.all,de_dis_dispatch_token_stalls1.store_queue_token_stall,de_dis_dispatch_token_stalls1.load_queue_token_stall taskset -c $C1 $T sepz ${G//x/ } 10 1 2>&1 | grep -E "sepz|cycles|instr|ls_|l2_|stall|elapsed"
