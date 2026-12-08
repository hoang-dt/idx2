#!/bin/bash
builtin cd /home/scratch.duongh_ent/idx2bench/fast || exit 1
g++ -O2 -mavx2 gather.cpp -o gather || exit 1
read C1 C16 < <(bash /home/scratch.duongh_ent/idx2bench/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
taskset -c $C1 ./gather
