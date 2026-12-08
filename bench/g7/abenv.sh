#!/bin/bash
# g7/abenv.sh <B env, comma-separated VAR=V> [rounds] [fields] [tols]: ab7.sh with extra env for v7 (csh-safe wrapper)
E=$1; shift
BENV=$E bash /home/scratch.duongh_ent/idx2bench/g7/ab7.sh "$@"
