#!/bin/bash
# on marie: copy the 4 timed fields to the shared scratch (staging for other hosts)
S=/home/scratch.duongh_ent/idx2bench/datastage; mkdir -p $S
for F in "nyx-temperature-[512-512-512]-Float32.raw" "hurricane-TC-[500-500-100]-Float32.raw" "scale-T-[1200-1200-98]-Float32.raw" "miranda-velocityx-[384-384-256]-Float64.raw"; do
  cp "/tmp/idx2bench/data/$F" "$S/$F"
done
ls -la $S
