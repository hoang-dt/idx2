#!/bin/bash
# Fetches the other codecs at the commits the comparison used (clean upstream checkouts, no local changes) and builds
# them the way the benchmark did, under $IDX2BENCH/ext/<codec> (build-<host> / install-<host>):
#   bash bench/ext/get_codecs.sh [codec ...]      (default: sz3 szx sperr mgard tthresh; add cusz for the GPU)
# Needs git, cmake >= 3.24, gcc, libzstd-dev, zlib1g-dev, OpenMP; cusz: CUDA ($CUDA_HOME). See bench/env.sh.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
mkdir -p "$E"
J=$IDX2BENCH_JOBS

# name, repository, commit (the versions of the benchmark: see bench/README.md)
fetch() {
  local d=$E/$1 url=$2 rev=$3
  if [ -d "$d/.git" ]; then
    [ "$(git -C "$d" rev-parse HEAD)" = "$rev" ] || { echo "$d is not at $rev: move it away or check it out"; exit 1; }
    return
  fi
  git init -q "$d"
  git -C "$d" remote add origin "$url"
  git -C "$d" fetch -q --depth 1 origin "$rev" || git -C "$d" fetch -q origin
  git -C "$d" checkout -q "$rev"
}

cm() { # source dir, build dir, cmake args...
  local s=$1 b=$2; shift 2
  cmake -S "$s" -B "$b" -DCMAKE_BUILD_TYPE=Release "$@" > "$b.cmake.log" 2>&1 || { tail -30 "$b.cmake.log"; exit 1; }
  cmake --build "$b" -j $J > "$b.build.log" 2>&1 || { grep -iE "error" -A3 "$b.build.log" | head -40; exit 1; }
}

sz3() {
  fetch SZ3 https://github.com/szcompressor/SZ3.git 28387bee81d54f00d4644b1e3f52424b1dcafcc1  # 3.4.1 (master)
  cm $E/SZ3 $E/SZ3/build-$H -DCMAKE_INSTALL_PREFIX=$E/SZ3/install-$H -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF \
    -DSZ3_USE_BUNDLED_ZSTD=OFF
  cmake --install $E/SZ3/build-$H > /dev/null
}

szx() {
  fetch SZx https://github.com/szcompressor/SZx.git 3a0f875afb0de045517aad150caa6f3842e867b5  # 1.1.1 + 5
  cm $E/SZx $E/SZx/build-$H -DCMAKE_INSTALL_PREFIX=$E/SZx/install-$H -DBUILD_SHARED_LIBS=ON -DSZx_BUILD_CUDA=OFF \
    -DSZx_INSTALL_CLI=ON
  cmake --install $E/SZx/build-$H > /dev/null
}

sperr() {
  fetch SPERR https://github.com/NCAR/SPERR.git 9a16ab0ea3af8f4d534634a51d51d65acb9fcb37  # 0.8.5 + 2
  cm $E/SPERR $E/SPERR/build-$H -DUSE_OMP=ON -DBUILD_CLI_UTILITIES=ON -DBUILD_SHARED_LIBS=ON -DBUILD_UNIT_TESTS=OFF
}

tthresh() {
  fetch tthresh https://github.com/rballester/tthresh.git 2dbad4ee811faa68d11f2e10d70ee179c636aeb9
  cm $E/tthresh $E/tthresh/build-$H
}

mgard() {
  local D=$E/mgard-deps
  mkdir -p $D
  [ -d $D/protobuf-src ] || git clone -q -b v3.21.12 --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/protocolbuffers/protobuf.git $D/protobuf-src
  cm $D/protobuf-src/cmake $D/protobuf-build -Dprotobuf_BUILD_SHARED_LIBS=ON -Dprotobuf_BUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX=$D/install
  cmake --install $D/protobuf-build > /dev/null
  fetch MGARD https://github.com/CODARcode/MGARD.git febe4511a3c4501a93178de3a69ba053734d131e  # 1.6.0 + 259
  PKG_CONFIG_PATH=$D/install/lib/pkgconfig:$D/install/lib64/pkgconfig:$PKG_CONFIG_PATH PATH=$D/install/bin:$PATH \
    cm $E/MGARD $E/MGARD/build-$H -DCMAKE_PREFIX_PATH=$D/install -DCMAKE_INSTALL_PREFIX=$E/MGARD/install-$H \
    -DMGARD_ENABLE_OPENMP=ON -DMGARD_ENABLE_SERIAL=ON -DMGARD_ENABLE_CLI=ON -DMGARD_ENABLE_DOCS=OFF -DBUILD_TESTING=OFF \
    -DMGARD_ENABLE_DATA_COMPATIBILITY=OFF -DMGARD_ENABLE_BENCHMARKS=OFF
  cmake --install $E/MGARD/build-$H > /dev/null
}

cusz() {
  fetch cuSZ https://github.com/szcompressor/cuSZ.git b63d8c68d3f8ce657a2cec1f3caa5e80e8ee95ed  # 0.19 + 1
  git -C $E/cuSZ submodule update -q --init --depth 1
  # cuSZ includes <cupti_activity.h> without adding CUPTI's include directory, and CMake's FindCUDAToolkit finds
  # CUPTI (the examples link CUDA::cupti) only when $CUDA_HOME/bin is on PATH: name both
  local P=$CUDA_HOME/extras/CUPTI
  cm $E/cuSZ $E/cuSZ/build-$H -DPSZ_BACKEND=cuda -DPSZ_BUILD_EXAMPLES=on -DCMAKE_CUDA_ARCHITECTURES="$IDX2BENCH_CUDA_ARCHS" \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCUDAToolkit_ROOT=$CUDA_HOME -DCUDA_cupti_LIBRARY=$P/lib64/libcupti.so \
    -DCMAKE_CXX_FLAGS=-I$P/include -DCMAKE_CUDA_FLAGS=-I$P/include -DCMAKE_EXE_LINKER_FLAGS=-L$P/lib64 \
    -DCMAKE_SHARED_LINKER_FLAGS=-L$P/lib64
}

for c in ${*:-sz3 szx sperr mgard tthresh}; do
  echo "== $c"
  $c
done
echo CODECS_OK
