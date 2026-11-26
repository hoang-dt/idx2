#!/bin/bash
# Run one idx2 variant on a field set, one process per field (pinned to its own core), RD only.
# Usage: run_variant.sh TAG "EXTRA ENCODE ARGS" [SET] [FIRST_CORE] [IDX2_BINARY]
# Environment variables (IDX2_*) are passed through to idx2App.
TAG=$1
EXTRA=$2
SET=${3:-dev}
core=${4:-2}
X=${5:-/home/scratch.duongh_ent/idx2bench/src/build-marie/Source/Applications/idx2App}
R=/home/scratch.duongh_ent/idx2bench/results
B=/home/scratch.duongh_ent/idx2bench/src/bench
mkdir -p $R
FIELDS=$(python3 -I -c "import sys; sys.path.insert(0,'$B'); import bench; print(' '.join(bench.SETS['$SET']))")
for f in $FIELDS; do
  n=$(echo $f | tr / _)
  python3 -I $B/bench.py --fields $f --codecs idx2 --idx2 "$X" --tag $TAG --idx2-extra "$EXTRA" --core $core \
    --out $R/var_${TAG}_$n.jsonl > $R/log_var_${TAG}_$n.txt 2>&1 &
  core=$((core+1)); [ $core -ge 32 ] && core=2
done
wait
echo "VARIANT_DONE $TAG"
