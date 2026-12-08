#!/bin/bash
# asm.sh: idx2V7Codec.cpp to assembly (the build's flags) -> fast/v7.s ; and the core clock vs TSC
S=/home/scratch.duongh_ent/idx2bench/srcfast
builtin cd $S/build-marie/Source/Core || exit 1
FL=$(grep CXX_FLAGS CMakeFiles/idx2Core.dir/flags.make | cut -d= -f2-)
DF=$(grep CXX_DEFINES CMakeFiles/idx2Core.dir/flags.make | cut -d= -f2-)
IN=$(grep CXX_INCLUDES CMakeFiles/idx2Core.dir/flags.make | cut -d= -f2-)
echo "flags: $FL"
g++ $DF $IN $FL -S -fverbose-asm -o /home/scratch.duongh_ent/idx2bench/fast/v7.s $S/Source/Core/idx2V7Codec.cpp && echo asm ok
cat > /tmp/clk.c <<'C'
#include <stdio.h>
#include <x86intrin.h>
int main(){ unsigned long long t0=__rdtsc(); volatile unsigned long x=1; unsigned long y=x; for(long i=0;i<1000000000L;i++){ __asm__ volatile("add $1, %0" : "+r"(y)); } unsigned long long t1=__rdtsc(); printf("dependent adds: %.3f tsc per add (1 core cycle each)\n",(double)(t1-t0)/1e9); return (int)y&1; }
C
gcc -O2 /tmp/clk.c -o /tmp/clk && read C1 C16 < <(bash $S/bench/pick_cores.sh 2 16 2>/dev/null) && taskset -c $C1 /tmp/clk
grep MHz /proc/cpuinfo | sort -t: -k2 -n | tail -3
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
