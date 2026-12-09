#!/bin/bash
# refbuild.sh: build idx2V7Tool in srcref (a git archive of a reference commit) -> bin/idx2V7Tool-ref
S=/home/scratch.duongh_ent/idx2bench/srcref
builtin cd $S || exit 1
find $S/bench -name "*.sh" -exec sed -i "s/\r//g" {} +
cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release > build-marie.cmake.log 2>&1 || { tail -20 build-marie.cmake.log; exit 1; }
cmake --build build-marie -j 32 --target idx2V7Tool > build-ref.log 2>&1 || { grep -E "error" build-ref.log | head; exit 1; }
cp build-marie/Source/Applications/idx2V7Tool /home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-ref && echo "built ref"
