#!/bin/bash
# Print "C1 C16": the idlest physical core and a comma list of the 16 idlest physical cores, judged over
# a few seconds of /proc/stat, counting a core as busy when it or its SMT sibling is (marie: 32 cores,
# siblings N and N+32). Usage: read C1 C16 < <(bash pick_cores.sh [seconds] [ncores])
SECS=${1:-5}
NC=${2:-16}
NPHYS=$(lscpu -p=CORE | grep -v '^#' | sort -un | wc -l)
NCPU=$(nproc --all)
a=$(grep '^cpu[0-9]' /proc/stat)
sleep $SECS
b=$(grep '^cpu[0-9]' /proc/stat)
paste <(echo "$a") <(echo "$b") | awk -v nphys=$NPHYS -v ncpu=$NCPU -v nc=$NC '
{
  n = NF / 2; t1 = 0; t2 = 0
  for (i = 2; i <= n; i++) t1 += $i
  for (i = n + 2; i <= NF; i++) t2 += $i
  id = ($(n + 5) + $(n + 6)) - ($5 + $6)
  cpu = substr($1, 4) + 0
  busy[cpu] = (t2 > t1) ? 1 - id / (t2 - t1) : 1
}
END {
  for (c = 0; c < nphys; c++) {
    s = busy[c]; if (c + nphys < ncpu && busy[c + nphys] > s) s = busy[c + nphys]
    load[c] = s
  }
  # selection sort by load
  for (k = 0; k < nphys; k++) {
    best = -1
    for (c = 0; c < nphys; c++) if (!(c in used) && (best < 0 || load[c] < load[best])) best = c
    used[best] = 1; order[k] = best
  }
  list = order[1]
  for (k = 2; k <= nc && k < nphys; k++) list = list "," order[k]
  printf "%d %s\n", order[0], list
  for (k = 0; k <= nc && k < nphys; k++) printf "core %d load %.2f\n", order[k], load[order[k]] > "/dev/stderr"
}'
