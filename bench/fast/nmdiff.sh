#!/bin/bash
# nmdiff.sh <bin A> <bin B>: idx2v7 text symbols whose size differs (or that exist in one only)
B=/home/scratch.duongh_ent/idx2bench/bin
for T in $1 $2; do nm -C -S --size-sort $B/$T | grep -E " [tTwW] " | grep "idx2v7" | awk '{size=$2; $1=""; $2=""; $3=""; print size "\t" substr($0, 4)}' | sort -k2 > /tmp/idx2bench/nm_$T.txt; done
join -t $'\t' -1 2 -2 2 -a1 -a2 -e MISSING -o 0,1.1,2.1 /tmp/idx2bench/nm_$1.txt /tmp/idx2bench/nm_$2.txt | awk -F'\t' '$2 != $3 {print $2 "\t" $3 "\t" substr($1, 1, 150)}' | head -40
