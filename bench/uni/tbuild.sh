#!/bin/bash
# Build CPU targets in a source tree on marie (Release): tbuild.sh <tree> <target...> -> bin/<target>-<tree>
# (e.g. tbuild.sh srcuni idx2V6Tool). Never build from src (GPU session's work tree).
S=/home/scratch.duongh_ent/idx2bench
T=$1; shift
builtin cd $S/$T || exit 1
[ -f build-marie/CMakeCache.txt ] || cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release > build-marie.cmake.log 2>&1
for G in "$@"; do
  cmake --build build-marie -j 32 --target $G > build-marie-$G.log 2>&1 || { grep -E "error|Error" -A3 build-marie-$G.log | head -60; exit 1; }
  B=$(find build-marie -name $G -type f -perm -u+x | head -1)
  cp "$B" $S/bin/$G-$T && echo "built $B -> bin/$G-$T"
done
