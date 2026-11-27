#!/bin/bash
bash /home/scratch.duongh_ent/idx2bench/ncux.sh "KLift2D" ${1:-5} ${2:-scale} ${3:-1e-4}
bash /home/scratch.duongh_ent/idx2bench/hotk.sh "KLift2D" ${1:-5} ${2:-scale} ${3:-1e-4} 3 > /dev/null
bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/byinst.sh 22
