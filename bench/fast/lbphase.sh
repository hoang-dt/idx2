#!/bin/bash
# lbphase.sh <tool> [NXxNYxNZ]: instructions and cycles per value of each lifting phase (perf stat differential, homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; G=${2:-512x512x512}; R=${REPS:-5}
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
NV=$(python3 -I -c "import math; print(math.prod(int(x) for x in '$G'.split('x')))")
declare -A I C
for P in 0 1 2 4 8; do
  O=$(LB_PHASE=$P perf stat -x, -e instructions,cycles taskset -c $C1 $T lift ${G//x/ } f32 $R 1 2>&1 >/dev/null)
  I[$P]=$(echo "$O" | grep instructions | cut -d, -f1); C[$P]=$(echo "$O" | grep cycles | cut -d, -f1)
done
for P in 1 2 4 8; do
  python3 -I -c "
i=(${I[$P]}-${I[0]})/($R*$NV); c=(${C[$P]}-${C[0]})/($R*$NV)
print('phase %d: %.2f instructions / value, %.2f cycles / value, IPC %.2f' % ($P, i, c, i / c))"
done
