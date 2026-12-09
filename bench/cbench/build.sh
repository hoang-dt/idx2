#!/bin/bash
# Builds the in-memory timing harnesses (cb_*.cpp, see cb_common.h) against the codecs of bench/ext/get_codecs.sh,
# with the flags each codec's own command-line tool is built with, and the original idx2 (0ce4423) with master's
# in-memory file store (idx2v10_memfiles.patch: FOpen + the idx2BenchV10 driver):
#   bash bench/cbench/build.sh          -> $BIN/cb_{sz3,szx,sperr,mgard,tthresh}, idx2BenchV10, idx2App-v10
# The original tree goes to $IDX2BENCH/srcv10 (git archive 0ce4423 of this repository + the patch).
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
C=$REPO/bench/cbench
mkdir -p $BIN
X="g++"
echo "== sz3"; $X -O3 -DNDEBUG -fopenmp -DSZ3_DEBUG_TIMINGS=0 -I$E/SZ3/include -I$E/SZ3/build-$H/include \
  $C/cb_sz3.cpp -o $BIN/cb_sz3 -lzstd
echo "== szx"; $X -O3 -DNDEBUG -fopenmp -I$E/SZx/install-$H/include/szx $C/cb_szx.cpp -o $BIN/cb_szx \
  -L$E/SZx/install-$H/lib -lSZx -Wl,-rpath,$E/SZx/install-$H/lib
echo "== sperr"; $X -O3 -DNDEBUG -std=gnu++20 -fopenmp -I$E/SPERR/build-$H -I$E/SPERR/include $C/cb_sperr.cpp \
  -o $BIN/cb_sperr -L$E/SPERR/build-$H/src -lSPERR -Wl,-rpath,$E/SPERR/build-$H/src
echo "== mgard"; $X -w -O3 -DNDEBUG -std=gnu++17 -fopenmp -DMGARD_ENABLE_OPENMP -DMGARD_ENABLE_SERIAL -DMGARD_ZSTD \
  -I$E/MGARD/include -I$E/MGARD/build-$H/include -isystem $E/mgard-deps/install/include $C/cb_mgard.cpp \
  -o $BIN/cb_mgard -L$E/MGARD/install-$H/lib -lmgard -ldl -L$E/mgard-deps/install/lib -lprotobuf -lz -lzstd \
  -Wl,-rpath,$E/MGARD/install-$H/lib:$E/mgard-deps/install/lib
echo "== tthresh"; $X -fopenmp -Wall -O3 -DNDEBUG -std=c++14 -I$E/tthresh/external -I$E/tthresh/src \
  $C/cb_tthresh.cpp -o $BIN/cb_tthresh

echo "== idx2 v1.0 (0ce4423) + in-memory files"
V=$IDX2BENCH/srcv10
if [ ! -f $V/Source/Applications/idx2BenchV10.cpp ]; then
  git -C $REPO rev-parse -q --verify 0ce4423^{commit} > /dev/null || { echo "need the repository's history (0ce4423)"; exit 1; }
  mkdir -p $V
  git -C $REPO archive 0ce4423 | tar -x -C $V
  (builtin cd $V && patch -s -p1 < $C/idx2v10_memfiles.patch)
fi
cp $C/cb_common.h $V/Source/Applications/
cmake -S $V -B $V/build-$H -DCMAKE_BUILD_TYPE=Release > $V/cmake.log
cmake --build $V/build-$H -j $IDX2BENCH_JOBS --target idx2BenchV10 idx2App > $V/build.log 2>&1 || { tail -30 $V/build.log; exit 1; }
cp $V/build-$H/Source/Applications/idx2BenchV10 $BIN/idx2BenchV10
cp $V/build-$H/Source/Applications/idx2App $BIN/idx2App-v10
ls -la $BIN/cb_* $BIN/idx2BenchV10 $BIN/idx2App-v10
echo BUILD_OK
