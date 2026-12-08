#!/bin/bash
F=/home/scratch.duongh_ent/idx2bench/fast
builtin cd $F || exit 1
g++ -O3 -march=native -fopenmp bw.cpp -o bw || exit 1
read C1 C16 < <(bash /home/scratch.duongh_ent/idx2bench/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
echo "== 1 thread (core $C1)"; OMP_NUM_THREADS=1 taskset -c $C1 ./bw 1024
echo "== 16 threads ($C16)"; OMP_NUM_THREADS=16 OMP_WAIT_POLICY=passive taskset -c $C16 ./bw 1024
echo "== 8 threads"; OMP_NUM_THREADS=8 OMP_WAIT_POLICY=passive taskset -c $C16 ./bw 1024
free -g | head -2
