#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=$S/results/gpu_idx2_cputol.jsonl; rm -f $O
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
$B "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 1 -1 0.0312500823909 0.00390625323679 0.000488281654598 6.10352068248e-05 7.6294008531e-06 9.53672752611e-07 | sed "s#^{#{\"field\":\"hurricane/TC\",#" >> $O
$B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 0.031249921553 0.00390626111332 0.000488281070226 6.10352906721e-05 7.62939564462e-06 9.53674455578e-07 | sed "s#^{#{\"field\":\"nyx/temperature\",#" >> $O
$B "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 1 -1 0.00390624270052 0.000488280902686 6.10350751611e-05 7.6293561391e-06 9.53675168594e-07 | sed "s#^{#{\"field\":\"scale/T\",#" >> $O
$B "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 1 -1 0.0312499168791 0.00390623960989 0.000488281059515 6.10351324393e-05 7.62939155492e-06 9.53673944364e-07 | sed "s#^{#{\"field\":\"miranda/velocityx\",#" >> $O
wc -l $O
