#!/bin/bash
# one/noavx.sh [tree]: syntax check of the v7 sources without AVX2 (the scalar paths) and with AVX2 + FMA
S=${1:-/home/scratch.duongh_ent/idx2bench/srconecpu}
cd $S || exit 1
for F in Source/Core/idx2V7Codec.cpp Source/Core/idx2V7Lift.cpp Source/Applications/idx2V7Tool.cpp; do
  g++ -std=c++17 -O1 -fopenmp -Wall -Wextra -Wno-unused-parameter -fsyntax-only -I Source/Core -I Source $F 2>&1 | grep -E "error|warning" | head -10
  echo "no-avx2 $F: done"
  g++ -std=c++17 -O1 -fopenmp -mavx2 -mfma -mbmi2 -Wall -Wextra -Wno-unused-parameter -fsyntax-only -I Source/Core -I Source $F 2>&1 | grep -E "error|warning" | head -10
  echo "avx2 $F: done"
done
