#!/bin/bash
# g7/ab77.sh <binA> [rounds] [fields] [tols]: GPU v7 of binary A vs GPU v7 of the srcg7 build (both IDX2GPU_V7=1),
# interleaved (ab7.sh's columns: "v6" = A, "v7" = the current build)
S=/home/scratch.duongh_ent/idx2bench
A=$1; shift
A=$A AENV=1 bash $S/g7/ab7v.sh "$@"
