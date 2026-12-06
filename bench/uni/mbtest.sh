#!/bin/bash
# quick idx2Bench check: mbtest.sh <idx2Bench> <field h|m|n|s> [ks] [extra args]
D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=passive
F_h="$D/hurricane-TC-[500-500-100]-Float32.raw"
F_m="$D/miranda-velocityx-[384-384-256]-Float64.raw"
F_n="$D/nyx-temperature-[512-512-512]-Float32.raw"
F_s="$D/scale-T-[1200-1200-98]-Float32.raw"
eval FILE=\$F_$2
B=$1; shift 2
KS=${1:-12}; shift
taskset -c 32-47 $B "$FILE" --ks $KS "$@" 2>&1 | grep "^@@\|GPU:\|rror\|ssert\|egmentation"
