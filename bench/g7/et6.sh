#!/bin/bash
# g7/et6.sh <field:tol,...> [binary]: GPU v6 encoder kernel times (srcfast/bench/uni/etrace6.sh), master build by default
S=/home/scratch.duongh_ent/idx2bench
bash $S/srcfast/bench/uni/etrace6.sh "$1" ${2:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench} 2>&1
