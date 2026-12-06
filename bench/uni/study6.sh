#!/bin/bash
# Symbol-scheme study on the v6 units (Source/Core/idx2V6Study.inc): study6.sh <out file> [ks] [fields]
# builds idx2V6Tool with -DIDX2V6_STUDY in srcuni/build-study, 1 thread, appends per (field, k) the scheme costs.
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=$1; KS=${2:-"4 8 12 16 20"}
FL=${3:-"hurricane miranda nyx scale"}
builtin cd $S/srcuni || exit 1
[ -f build-study/CMakeCache.txt ] || cmake -S . -B build-study -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-DIDX2V6_STUDY > build-study.cmake.log 2>&1
cmake --build build-study -j 32 --target idx2V6Tool > build-study.log 2>&1 || { grep -E "error" -A3 build-study.log | head -40; exit 1; }
X=$(find build-study -name idx2V6Tool -type f -perm -u+x | head -1)
for F in $FL; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    echo "== $F k$K" >> $O
    IDX2V6_STUDY=$O $X c $A $E "" 1 1 > /dev/null || echo "FAIL $F $K" >> $O
  done
done
echo done
