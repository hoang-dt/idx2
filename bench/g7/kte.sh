#!/bin/bash
# g7/kte.sh <env VAR=V,..> <runs> <field:tol ...>: KRecord7 + KRansEnc7 encode times (gk7.sh) under the env
E=$1; N=$2; shift 2
export $(echo $E | tr , ' ')
for C in "$@"; do
  F=${C%:*}; T=${C#*:}
  V=""
  for I in $(seq $N); do
    V="$V $(bash /home/scratch.duongh_ent/idx2bench/g7/gk7.sh $F $T | awk '/^decode/{exit} $2=="KRecord7"{r=$1} $2=="KRansEnc7"{e=$1} END{printf "%.1f+%.1f=%.1f", r, e, r+e}')"
  done
  echo "$E $C:$V"
done
