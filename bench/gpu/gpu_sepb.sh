#!/bin/bash
for b in 32 16; do echo "### SEPBRICK $b"; IDX2GPU_SEPBRICK=$b bash /home/scratch.duongh_ent/idx2bench/gpu_sep.sh; done
