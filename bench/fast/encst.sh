#!/bin/bash
# encst.sh <tool> <field> <k> [threads]: the last encoder stage lines of a run1
TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $1 $2 $3 ${4:-1} > /tmp/idx2bench/encst.txt 2>&1
grep "v7 enc ms" /tmp/idx2bench/encst.txt | tail -1; grep "v7 enc unit" /tmp/idx2bench/encst.txt | tail -1; tail -1 /tmp/idx2bench/encst.txt | sed 's/.*"enc_s"/"enc_s"/'
