#!/bin/bash
# g7/tl7e.sh <env VAR=V,...> <field> <tol> <enc|dec>: tl7.sh with extra env
E=$1; shift
export $(echo $E | tr , ' ')
bash /home/scratch.duongh_ent/idx2bench/g7/tl7.sh "$@"
