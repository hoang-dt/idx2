#!/bin/bash
# hannot.sh <symbol substring> [min %]: annotate the last perf.data (homer) for the first symbol matching
P=/tmp/idx2bench/perf.data
S=$(perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep "$1" | head -1 | sed 's/^ *[0-9.]*% *\[.\] //' | sed 's/ *- *- *$//')
echo "symbol: $S"
perf annotate -i $P --stdio "$S" 2>/dev/null | awk -v m=${2:-1.0} '{ if ($1+0 >= m) print }' | head -${TOPN:-70}
