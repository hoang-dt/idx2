#!/bin/bash
# hdrsrc.sh <tool> <field> <k> <threads> [reps]: perf record of repeated decodes, samples by source line (v7 codec)
bash /home/scratch.duongh_ent/idx2bench/fast/hdr.sh "$@" > /dev/null 2>&1
perf report -i /tmp/idx2bench/perf.data --stdio --sort srcline 2>/dev/null | grep -v "^#" | grep "${SRC:-idx2V7Codec}" | head -${LINES:-70}
