#!/bin/bash
# splitrd.sh <idx2App> <out dir>: progressive-off RD sweep of every field (bench.SETS["full"], bench.py's idx2 sweep:
# tolerance = range x 2^-k, k = 5..32 step 3, sizes incl. metadata) with <idx2App>, as bench/repro.sh's rd step, into
# <out dir>/rd_off.jsonl; compare with python3 -I bench/fast/splitrd.py <new rd_off> <master rd_off> <rd_on>.
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
A=$1; O=$2; mkdir -p $O
J=$O/rdjobs.txt
python3 -I - "$REPO/bench" "$O" "$A" > $J <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import bench
for f in bench.SETS["full"]:
  print(f"{f} idx2 idx2-off {sys.argv[2]}/rd_off.jsonl {sys.argv[3]} -- --progressive 0")
EOF
read C1 CS < <(bash $REPO/bench/pick_cores.sh 5 $(( ${RD_CORES:-24} - 1 )) 2> /dev/null)
IDX2_BENCH_META=1 python3 -I $REPO/bench/run_jobs.py --cores "$C1,$CS" --jobs $J
wc -l $O/rd_off.jsonl
