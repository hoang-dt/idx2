#!/bin/bash
# g7/cdec.sh <stream> [threads]: CPU v7 decode of a stream (exit code, messages)
S=/home/scratch.duongh_ent/idx2bench
$S/srcg7/build-gpucheck/Source/Applications/idx2V7Tool d $1 /tmp/idx2bench/g7e/cdec.raw ${2:-1}; echo "exit $?"
ls -la $1 /tmp/idx2bench/g7e/cdec.raw 2>&1 | tail -2
