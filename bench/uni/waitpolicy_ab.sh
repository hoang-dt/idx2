#!/bin/bash
# Does a build with the library's wait-policy hook (Source/Core/idx2WaitPolicy.cpp) run at the passive policy's speed?
# idx2Bench at 16 threads with no OMP_WAIT_POLICY in the environment: the new build (new) and a build without the hook
# (old), plus the old build with OMP_WAIT_POLICY=passive (oldp). ROUNDS rounds, the variant order rotated per round,
# each invocation on the 16 idlest physical cores picked right before it (bench/pick_cores.sh).
#   bash bench/uni/waitpolicy_ab.sh <new idx2Bench> <old idx2Bench> <out.jsonl>   (env FIELDS, KS, ROUNDS)
# Then: python3 -I bench/uni/waitpolicy_sum.py <out.jsonl>
NEW=$1; OLD=$2; O=$3
[ -n "$O" ] || { echo "usage: $0 <new idx2Bench> <old idx2Bench> <out.jsonl>"; exit 1; }
FIELDS=${FIELDS:-"miranda/velocityx hurricane/TC nyx/temperature scale/T"}
KS=${KS:-8,12,16,20}
ROUNDS=${ROUNDS:-3}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
: > $O
V=(new old oldp)
for r in $(seq $ROUNDS); do
  for F in $FIELDS; do
    P=$(cd $REPO/bench && python3 -I -c "import sys; sys.path.insert(0, '.'); import bench; print(bench.stage('$F')[0])")
    for i in 0 1 2; do
      v=${V[$(( (i + r) % 3 ))]}
      read a1 C < <(bash $REPO/bench/pick_cores.sh 2 16 2> /dev/null)
      case $v in
        new)  X=$NEW; E=(env -u OMP_WAIT_POLICY) ;;
        old)  X=$OLD; E=(env -u OMP_WAIT_POLICY) ;;
        oldp) X=$OLD; E=(env OMP_WAIT_POLICY=passive) ;;
      esac
      "${E[@]}" taskset -c $C $X $P --modes cpu12,cpu6 --ks $KS --threads 16 --reps 3 --tag $v 2> /dev/null | \
        grep "^@@ " | sed "s/^@@ {/{\"round\":$r,/" >> $O
    done
  done
  echo "round $r done $(date +%T)"
done
