#!/bin/bash
# encoder / decoder stage profiles (IDX2_PROF) of two idx2Bench builds, cpu12 1 thread: mbstage.sh <binA> <binB> [field] [k] [core]
D=/tmp/idx2bench/data
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw"; F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw"; F_s="$D/scale-T-[1200-1200-98]-Float32.raw"
eval FILE=\$F_${3:-h}
export IDX2_PROF=1 OMP_WAIT_POLICY=passive
for r in 1 2; do
  for B in $1 $2; do
    echo "== $(basename $B)"
    taskset -c ${5:-50} $B "$FILE" --ks ${4:-4} --threads 1 --reps 2 --modes cpu12 2>&1 | grep "^prof\|^sigprof\|^dprof\|^@@" | sed 's/"enc_all.*//; s/^@@.*"psnr"/@@ psnr/'
  done
done
