#!/bin/bash
# lb.sh <tool> <threads> [env...]: lifting kernel bench (GEOMS: list of NXxNYxNZ, f32), pinned
B=/home/scratch.duongh_ent/idx2bench
T=$1; TH=$2; shift 2
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for G in ${GEOMS:-512x512x512 500x500x100 1200x1200x98}; do
  env "$@" OMP_WAIT_POLICY=passive taskset -c $CPUS $T lift ${G//x/ } f32 ${REPS:-3} $TH
done
