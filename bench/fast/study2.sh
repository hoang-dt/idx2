#!/bin/bash
# study2.sh "<schemes>" [points]: the study on existing dumps (/tmp/idx2bench/q), against v6's bytes
B=/home/scratch.duongh_ent/idx2bench
g++ -O2 -march=native -std=c++17 $B/srcfast/bench/fast/study.cpp -o $B/fast/study || exit 1
SCH=$1
PTS=${2:-"hurricane.k8:1001872 hurricane.k12:5302832 hurricane.k16:14351480 miranda.k8:377464 miranda.k12:1646936 miranda.k16:4499504 nyx.k8:449792 nyx.k12:4674432 nyx.k16:33425424 scale.k8:1043888 scale.k12:10610568 scale.k16:46998736"}
for P in $PTS; do
  N=${P%%:*}; R=${P#*:}
  echo "== $N (v6 $R B)"
  $B/fast/study /tmp/idx2bench/q/$N.q $R $SCH | grep -v "^units"
done
