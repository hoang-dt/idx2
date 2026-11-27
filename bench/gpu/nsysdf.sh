#!/bin/bash
export IDX2GPU_DF64=$1 IDX2GPU_DF64D=$1
bash /home/scratch.duongh_ent/idx2bench/gpu_nsys.sh ${2:-hurricane} ${3:-1e-6}
