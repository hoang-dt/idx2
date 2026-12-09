#!/bin/bash
# g7/wall.sh: wstat.sh (v7, CPU streams) and wstat6.sh (v6) for the 4 fields at 1e-2 1e-4 1e-6
for F in nyx hurricane scale miranda; do for E in 1e-2 1e-4 1e-6; do
  echo "== $F $E"; bash /home/scratch.duongh_ent/idx2bench/g7/wstat.sh $F $E | grep -v slowest; bash /home/scratch.duongh_ent/idx2bench/g7/wstat6.sh $F $E
done; done
