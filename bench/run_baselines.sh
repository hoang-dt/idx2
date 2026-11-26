#!/bin/bash
# Run the reference codecs (tthresh, SZx) and baseline idx2 on a field set, one process per field/codec,
# each pinned to its own physical core. RD numbers only (timings from parallel runs are indicative).
SET=${1:-dev}
CODECS=${2:-"tthresh szx idx2"}
R=/home/scratch.duongh_ent/idx2bench/results
B=/home/scratch.duongh_ent/idx2bench/src/bench
mkdir -p $R
FIELDS=$(python3 -I -c "import sys; sys.path.insert(0,'$B'); import bench; print(' '.join(bench.SETS['$SET']))")
core=2
for f in $FIELDS; do
  for c in $CODECS; do
    tag=$c; [ $c = idx2 ] && tag=idx2-base
    n=$(echo $f | tr / _)
    python3 -I $B/bench.py --fields $f --codecs $c --tag $tag --core $core --out $R/ref_${c}_$n.jsonl > $R/log_${c}_$n.txt 2>&1 &
    core=$((core+1)); [ $core -ge 30 ] && core=2
  done
done
wait
echo BASELINES_DONE
