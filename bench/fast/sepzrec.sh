#!/bin/bash
# sepzrec.sh <tool> <geom> <phase> ENV=v,...: perf record of the sepz microbenchmark, top symbols (homer)
B=/home/scratch.duongh_ent/idx2bench
T=$1; G=$2; PH=$3; S=${4:-X=0}
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
P=/tmp/idx2bench/perf.data
env ${S//,/ } LB_PHASE=$PH perf record -q -o $P taskset -c $C1 $T sepz ${G//x/ } 10 1 2>&1 | tail -1
perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep -v "^$" | head -${TOPN:-14} | cut -c1-150
