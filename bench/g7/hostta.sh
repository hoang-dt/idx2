#!/bin/bash
# g7/hostta.sh <field:tol,...> [env VAR=V,...]: hostt.sh for several cases
for C in $(echo $1 | tr , ' '); do
  echo "== $C"
  bash /home/scratch.duongh_ent/idx2bench/g7/hostt.sh ${C%%:*} ${C##*:} $2
done
