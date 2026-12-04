#!/bin/bash
bash /home/scratch.duongh_ent/idx2bench/ncux.sh "$1" ${2:-0} ${3:-scale} ${4:-1e-2}
bash /home/scratch.duongh_ent/idx2bench/hotk.sh "$1" ${2:-0} ${3:-scale} ${4:-1e-2} 3 > /dev/null
bash /home/scratch.duongh_ent/idx2bench/src/bench/gpu/byinst.sh ${5:-22}
