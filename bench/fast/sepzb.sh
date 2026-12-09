#!/bin/bash
# sepzb.sh <tool> <geom nx ny nz passes> <threads> ENV=v ...: sepz microbenchmark per env setting (pinned)
B=/home/scratch.duongh_ent/idx2bench
T=$1; G=$2; TH=$3; shift 3
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for S in "$@"; do
  echo "$S: $(env ${S//,/ } OMP_WAIT_POLICY=passive taskset -c $CPUS $T sepz ${G//x/ } 5 $TH)"
done
