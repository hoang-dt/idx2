#!/bin/bash
# g7/kt.sh <kernel> <runs> <field:tol ...>: the kernel's total time (gk7.sh, the encode part) over runs, per case
K=$1; N=$2; shift 2
for C in "$@"; do
  F=${C%:*}; E=${C#*:}
  V=""
  for I in $(seq $N); do
    V="$V $(bash /home/scratch.duongh_ent/idx2bench/g7/gk7.sh $F $E | awk -v k=$K '/^decode/{exit} $2==k {print $1}')"
  done
  echo "$C $K:$V"
done
