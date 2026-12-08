#!/bin/bash
# g7/ab7r.sh <reps> [rounds] [fields] [tols]: ab7.sh with REPS=<reps> (the bench's minimum over more repetitions: less
# host noise)
R=$1; shift
REPS=$R bash /home/scratch.duongh_ent/idx2bench/g7/ab7.sh "$@"
