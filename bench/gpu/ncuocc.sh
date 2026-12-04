#!/bin/bash
# ncuocc.sh <kernel regex> <skip> <field> <tol>: ncux.sh + launch/occupancy/memory details
bash /home/scratch.duongh_ent/idx2bench/ncux.sh "$@"
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
ncu -i /tmp/idx2bench/ncu/x.ncu-rep --page details --print-units base 2>/dev/null | grep -E "Block Limit|Waves Per SM|Shared Memory Configuration Size|Dynamic Shared|Grid Size|Block Size|L2 Hit|L1/TEX Hit|Mem Busy|Max Bandwidth|Registers"
