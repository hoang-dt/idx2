#!/bin/bash
# one/csame.sh [binA] [binB] [fields] [tols] [threads]: CPU v7 streams (idx2V7Tool c) and decodes (idx2V7Tool d) of two
# binaries identical? (default: one/ref vs srcone), per thread count
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/csame; mkdir -p $T
BA=${1:-$S/one/ref/idx2V7Tool}; BB=${2:-$S/srcone/build-gpucheck/Source/Applications/idx2V7Tool}
N=0; OK=0
for F in ${3:-nyx hurricane scale miranda}; do
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for E in ${4:-1e-2 1e-3 1e-4 1e-5 1e-6}; do
    for TH in ${5:-1 16}; do
      rm -f $T/a.bin $T/b.bin $T/a.raw $T/b.raw
      $BA c $A $E $T/a.bin $TH > /dev/null 2>&1
      $BB c $A $E $T/b.bin $TH > /dev/null 2>&1
      $BA d $T/a.bin $T/a.raw $TH > /dev/null 2>&1
      $BB d $T/b.bin $T/b.raw $TH > /dev/null 2>&1
      R1=DIFFERENT; cmp -s $T/a.bin $T/b.bin && R1=same
      R2=DIFFERENT; cmp -s $T/a.raw $T/b.raw && R2=same
      N=$((N + 1)); [ $R1 = same ] && [ $R2 = same ] && OK=$((OK + 1))
      printf "%-10s %s t%-2s stream %s (%s bytes), decode %s\n" $F $E $TH $R1 "$(stat -c %s $T/b.bin 2>/dev/null)" $R2
    done
  done
done
echo "$OK / $N identical"
