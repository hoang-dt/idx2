#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gmeta; rm -rf $T; mkdir -p $T
B=$S/src/build-gpu-nofmad/Source/Applications/idx2App
$B --encode "$D/nyx-temperature-[512-512-512]-Float32.raw" --tolerance 18673.0567 --out_dir $T > /dev/null 2>&1
grep -E "num-levels|separable|wavelet|min-bit|rounding|transform|version|brick-size" $T/nyx/temperature.idx2
