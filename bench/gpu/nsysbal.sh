#!/bin/bash
export IDX2GPU_STEPBAL=$1
bash /home/scratch.duongh_ent/idx2bench/gpu_nsys.sh ${2:-nyx} ${3:-1e-4}
