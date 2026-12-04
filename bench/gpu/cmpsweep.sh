#!/bin/bash
# compare two sweeps in results/ with cuSZ: cmpsweep.sh <old name> <new name>
R=/home/scratch.duongh_ent/idx2bench/results
python3 /home/scratch.duongh_ent/idx2bench/src/bench/gpu/cmpsweep.py $R/${1:-gpu_idx2_v14}.jsonl $R/${2:-gpu_idx2_v15}.jsonl $R/gpu_cusz.jsonl
