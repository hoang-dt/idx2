#!/bin/bash
# Reproduces the comparison of idx2 (progressive on / off, CPU and GPU) with SPERR, tthresh, SZ3, MGARD, SZx, the
# original idx2 and cuSZ: bash bench/repro.sh <step> ...   (steps in order; paths and settings: bench/env.sh)
#   codecs     fetch the other codecs at the benchmark's commits and build them (bench/ext/get_codecs.sh)
#   data       download the SDRBench fields (bench/data/get_sdrbench.sh)
#   build      idx2 CPU-only build (idx2App-cpu, idx2Bench-cpu), the timing harnesses and the original idx2
#   build-gpu  idx2 GPU build (idx2Bench-gpu) and cusz_bench
#   check      each timing harness codes what its codec's tool codes (bench/cbench/check.py)
#   rd         rate-distortion sweeps, 31 fields x 8 codecs (bench.py through run_jobs.py; many hours: tthresh and
#              MGARD are slow; RD_CORES = number of cores, default 24)
#   cpu        CPU timing in memory, every codec alike (bench/cbench/speed.sh), then the 16-thread runs again
#              with OMP_WAIT_POLICY=passive (~3.5 h; run alone)
#   gpu        GPU timing: idx2 and cuSZ in one session (bench/gpu/session.sh; run alone)
#   figures    export the CSVs and draw the figures into $RES/fig/out (bench/figures/make_figures.py)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p $BIN $RES/fig
J=$IDX2BENCH_JOBS

step_codecs() { bash $REPO/bench/ext/get_codecs.sh sz3 szx sperr mgard tthresh cusz; }
step_data() { bash $REPO/bench/data/get_sdrbench.sh; }

step_build() {
  local B=$REPO/build-cpu-$H
  cmake -S $REPO -B $B -DCMAKE_BUILD_TYPE=Release > $B.cmake.log
  cmake --build $B -j $J --target idx2App idx2Bench > $B.log 2>&1 || { tail -30 $B.log; exit 1; }
  cp $B/Source/Applications/idx2App $BIN/idx2App-cpu
  cp $B/Source/Applications/idx2Bench $BIN/idx2Bench-cpu
  bash $REPO/bench/cbench/build.sh
}

step_build-gpu() {
  local B=$REPO/build-gpu-$H C=$E/cuSZ CB=$E/cuSZ/build-$H
  cmake -S $REPO -B $B -DCMAKE_BUILD_TYPE=Release -DIDX2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$IDX2BENCH_CUDA_ARCHS" \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc > $B.cmake.log
  cmake --build $B -j $J --target idx2Bench > $B.log 2>&1 || { tail -30 $B.log; exit 1; }
  cp $B/Source/Applications/idx2Bench $BIN/idx2Bench-gpu
  $CUDA_HOME/bin/nvcc -O3 -std=c++17 -arch=sm_89 -I$C/psz/include -I$C/portable/include \
    -I$CUDA_HOME/extras/CUPTI/include $REPO/bench/gpu/cusz_bench.cu -o $BIN/cusz_bench -L$CB -lcusz -lpsz_cu_utils \
    -lpsz_cu_core -lpsz_cu_mem -Xlinker -rpath=$CB -Xlinker -rpath=$CB/codec/hf -Xlinker -rpath=$CB/codec/fzg \
    -Xlinker -rpath=$CUDA_HOME/extras/CUPTI/lib64 2>&1 | grep -v -i warning || true
  ls -la $BIN/idx2Bench-gpu $BIN/cusz_bench
}

step_check() { python3 -I $REPO/bench/cbench/check.py; }

step_rd() {
  # one job per (field, codec): bench.py's default sweep of the codec (idx2: tolerance = range x 2^-k, k = 5..32
  # step 3; sizes = every file incl. the .idx2 metadata, IDX2_BENCH_META=1)
  local jobs=$RES/fig/rdjobs.txt
  python3 -I - "$REPO/bench" "$RES/fig" "$BIN" > $jobs <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import bench
R, B = sys.argv[2], sys.argv[3]
for f in bench.SETS["full"]:
  print(f"{f} idx2 idx2-on {R}/rd_on.jsonl {B}/idx2App-cpu")
  print(f"{f} idx2 idx2-off {R}/rd_off.jsonl {B}/idx2App-cpu -- --progressive 0")
  print(f"{f} idx2 idx2-v10 {R}/rd_v10.jsonl {B}/idx2App-v10")
  for c in ("sperr", "sz3", "szx", "mgard", "tthresh"):
    print(f"{f} {c} {c} {R}/rd_{c}.jsonl")
EOF
  read C1 CS < <(bash $REPO/bench/pick_cores.sh 5 $(( ${RD_CORES:-24} - 1 )) 2> /dev/null)
  IDX2_BENCH_META=1 python3 -I $REPO/bench/run_jobs.py --cores "$C1,$CS" --jobs $jobs
}

step_cpu() {
  bash $REPO/bench/cbench/speed.sh $RES/fig/cpu_mem.jsonl
  T1=0 ROUNDB=0 OMP_WAIT_POLICY=passive bash $REPO/bench/cbench/speed.sh $RES/fig/cpu_mem_p.jsonl
}

step_gpu() { bash $REPO/bench/gpu/session.sh $RES/fig/gpu; }

step_figures() {
  local W=$RES/fig/out
  mkdir -p $W/data
  python3 -I $REPO/bench/export_csv.py $RES $W/data fig/cpu_mem.jsonl fig/cpu_mem_p.jsonl
  cp $RES/fig/gpu_idx2.jsonl $W/data/gpu_idx2.jsonl
  cp $RES/fig/gpu_cusz.jsonl $W/data/gpu_cusz.jsonl
  python3 -I $REPO/bench/figures/make_figures.py $W
  ls $W/fig
}

[ $# -gt 0 ] || { sed -n '2,17p' "$0"; exit 1; }
for s in "$@"; do
  echo "== $s ($(date +%T))"
  step_$s
done
