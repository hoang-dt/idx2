#!/bin/bash
# hsrcall.sh: all source lines of the last perf.data (homer) for the v7 sources
perf report -i /tmp/idx2bench/perf.data --stdio --sort srcline 2>/dev/null | grep idx2V7 | head -${N:-3000}
