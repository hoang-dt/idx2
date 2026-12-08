#!/bin/bash
# lbz.sh <tool> <threads> <geom> <LB_ZCH> ZLANES...: inverse Z of the lift microbenchmark per IDX2V7_ZLANES
B=/home/scratch.duongh_ent/idx2bench
T=$1; TH=$2; G=$3; ZC=$4; shift 4
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for Z in "$@"; do
  echo "ZLANES=$Z: $(IDX2V7_ZLANES=$Z LB_ZCH=$ZC LB_PHASE=8 OMP_WAIT_POLICY=passive taskset -c $CPUS $T lift ${G//x/ } f32 5 $TH | grep -o '"iz_ms":[0-9.]*,"fxy_mbs[^,]*' | cut -d, -f1)"
done
