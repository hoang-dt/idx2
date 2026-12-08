#!/bin/bash
# hann2.sh <tool> <field> <k> <symbol substring> [min %]: record a c run on homer, annotate a symbol (asm only, hot lines)
bash /home/scratch.duongh_ent/idx2bench/fast/hperf.sh $1 $2 $3 1 record > /dev/null
P=/tmp/idx2bench/perf.data
S=$(perf report -i $P --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep "$4" | head -1 | sed 's/^ *[0-9.]*% *\[.\] //' | sed 's/ *- *- *$//')
echo "symbol: $S"
perf annotate -i $P --stdio --no-source "$S" 2>/dev/null | awk -v m=${5:-0.5} '{ if ($1+0 >= m) print }' | head -150
