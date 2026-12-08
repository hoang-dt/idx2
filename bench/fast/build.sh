#!/bin/bash
# build.sh [targets...]: configure (once) and build srcfast's targets, copy to bin/<target>-srcfast
S=/home/scratch.duongh_ent/idx2bench/srcfast
builtin cd $S || exit 1
cmake -S . -B build-marie -DCMAKE_BUILD_TYPE=Release > build-marie.cmake.log 2>&1 || { tail -20 build-marie.cmake.log; exit 1; }
bash $S/bench/uni/tbuild.sh srcfast ${@:-idx2V7Tool idx2Bench}
