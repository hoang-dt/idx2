# Paths and settings of the benchmark, sourced by the bench scripts (override any of them in the environment).
# Layout under $IDX2BENCH: ext/ (other codecs, bench/ext/get_codecs.sh), data/ (SDRBench, bench/data/get_sdrbench.sh),
# bin/ (idx2 and harness binaries), results/ (JSONL rows; results/fig: this comparison).
: "${IDX2BENCH:=/home/scratch.duongh_ent/idx2bench}"
: "${IDX2BENCH_HOST:=marie}"                  # suffix of the codecs' build-<host> / install-<host> directories
: "${IDX2BENCH_DATA:=$IDX2BENCH/data}"
: "${IDX2BENCH_TMP:=/tmp/idx2bench}"          # staged raw inputs and work files: a local disk (page-cached)
: "${CUDA_HOME:=/usr/local/cuda-13.1.0}"
: "${IDX2BENCH_GPU:=1}"                       # CUDA device, PCI bus order (marie: 1 = RTX 6000 Ada)
: "${IDX2BENCH_CUDA_ARCHS:=86;89}"
: "${IDX2BENCH_JOBS:=16}"                     # build parallelism
export IDX2BENCH IDX2BENCH_HOST IDX2BENCH_DATA IDX2BENCH_TMP CUDA_HOME IDX2BENCH_GPU IDX2BENCH_CUDA_ARCHS IDX2BENCH_JOBS
E=$IDX2BENCH/ext
BIN=$IDX2BENCH/bin
RES=$IDX2BENCH/results
H=$IDX2BENCH_HOST
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
