#!/bin/bash
# sepzp.sh <tool> <nx> <ny> <nz> ENV=v,...: sepz for 1, 2, 4 passes
for P in 1 2 4; do bash /home/scratch.duongh_ent/idx2bench/fast/sepzb.sh $1 ${2}x${3}x${4}x$P 1 ${5:-X=0}; done
