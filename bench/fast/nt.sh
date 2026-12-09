#!/bin/bash
for T in 1 16; do bash /home/scratch.duongh_ent/idx2bench/fast/envsweep3.sh /home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast ${F:-nyx} ${K:-16} $T ${V:-IDX2V7_NT} 0 1 0 1; done
