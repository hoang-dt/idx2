#!/bin/bash
# dst.sh <tool> <field> <k> <threads>: decoder stage lines (last run)
TAILN=60 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh $1 $2 $3 $4 > /tmp/idx2bench/dst.txt 2>&1
grep "v7 dec ms" /tmp/idx2bench/dst.txt | tail -1; grep "v7 dec units" /tmp/idx2bench/dst.txt | tail -1 | cut -c1-120; tail -1 /tmp/idx2bench/dst.txt | sed 's/.*"enc_s"/"enc_s"/'
