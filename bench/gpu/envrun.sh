#!/bin/bash
# run another bench/gpu script with environment settings: envrun.sh VAR=val[,VAR2=val2] <script> [args]
E=$1; shift
for kv in $(echo $E | tr , " "); do export "$kv"; done
bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/"$@"
