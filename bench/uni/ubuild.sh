#!/bin/bash
# Build idx2App in a source tree on marie (Release) and snapshot it: ubuild.sh <tree under idx2bench> <tag>
# -> bin/idx2App-<tag>. Trees: srcuni (task idx2_unified); never build from src (GPU session's work tree).
S=/home/scratch.duongh_ent/idx2bench
builtin cd $S/$1 || exit 1
[ -f build-marie/CMakeCache.txt ] || cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release > build-marie.cmake.log 2>&1
cmake --build build-marie -j 32 --target idx2App > build-marie.log 2>&1 || { grep -E "error|Error" build-marie.log | head -30; exit 1; }
B=$(find build-marie -name idx2App -type f -perm -u+x | head -1)
cp "$B" $S/bin/idx2App-$2 && echo "built $B -> bin/idx2App-$2"
