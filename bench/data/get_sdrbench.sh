#!/bin/bash
# Downloads and extracts the SDRBench datasets of the benchmark (https://sdrbench.github.io/datasets.html) into
# $IDX2BENCH_DATA, then checks that every field of bench/bench.py (FIELDS) is there with the right size.
#   bash bench/data/get_sdrbench.sh [miranda hurricane nyx scale qmcpack]     (~12 GB of archives, ~13 GB extracted)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
U=https://g-d0cd3f.fd635.8443.data.globus.org/raw-data
declare -A URL=(
  [miranda]=$U/Miranda/SDRBENCH-Miranda-256x384x384.tar.gz
  [hurricane]=$U/Hurricane-ISABEL/SDRBENCH-Hurricane-ISABEL-100x500x500.tar.gz
  [nyx]=$U/EXASKY/NYX/SDRBENCH-EXASKY-NYX-512x512x512.tar.gz
  [scale]=$U/SCALE_LETKF/SDRBENCH-SCALE-98x1200x1200.tar.gz
  [qmcpack]=$U/QMCPACK/SDRBENCH-QMCPack.tar.gz
)
mkdir -p "$IDX2BENCH_DATA"
for d in ${*:-miranda hurricane nyx scale qmcpack}; do
  a=$IDX2BENCH_DATA/$(basename ${URL[$d]})
  if [ ! -f "$a.done" ]; then
    echo "== $d: ${URL[$d]}"
    curl -fL --retry 3 -o "$a" "${URL[$d]}"
    tar -xzf "$a" -C "$IDX2BENCH_DATA"
    rm -f "$a"
    touch "$a.done"
  fi
done
# every field bench.py uses: present, with nx * ny * nz values
python3 -I - "$REPO/bench" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
import bench
bad = 0
for key, (rel, dims, dtype) in bench.FIELDS.items():
  p = f"{bench.DATA}/{rel}"
  want = dims[0] * dims[1] * dims[2] * (4 if dtype == "float32" else 8)
  if not os.path.exists(p) or os.path.getsize(p) != want:
    print(f"missing or wrong size: {key}: {p} (want {want} bytes)")
    bad += 1
print("DATA_OK" if not bad else f"DATA: {bad} fields missing")
sys.exit(1 if bad else 0)
EOF
