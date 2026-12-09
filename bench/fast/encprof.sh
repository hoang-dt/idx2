#!/bin/bash
# encprof.sh <tool> <field> <k> <threads>: the encoder profile lines of the last rep
TAILN=40 bash /home/scratch.duongh_ent/idx2bench/fast/run1.sh "$@" | grep -a "v7 enc\|enc_mbs" | tail -3
