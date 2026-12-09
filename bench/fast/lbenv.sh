#!/bin/bash
# lbenv.sh <tool> <threads> <geom> "ENV=a" "ENV=b": lift microbenchmark (fxy fz ixy iz ms) per env, 2 rounds
B=/home/scratch.duongh_ent/idx2bench
T=$1; TH=$2; G=$3; shift 3
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for R in 1 2; do for S in "$@"; do
  echo "$S: $(env ${S//,/ } OMP_WAIT_POLICY=passive taskset -c $CPUS $T lift ${G//x/ } f32 5 $TH | cut -c40-200)"
done; done
