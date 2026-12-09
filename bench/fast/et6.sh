#!/bin/bash
# et6.sh <cases> [binary]: GPU v6 encoder kernel times (bench/uni/etrace6.sh) with the master build by default
S=/home/scratch.duongh_ent/idx2bench
bash $S/srcfast/bench/uni/etrace6.sh "$1" ${2:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench}
