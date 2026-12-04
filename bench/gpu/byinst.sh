#!/bin/bash
BYINST=1 python3 /home/scratch.duongh_ent/idx2bench/src/bench/gpu/ncu_hot.py /tmp/idx2bench/ncu/src.csv ${1:-32}
