#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/fcmp; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad/Source/Cuda/idx2GpuBench
F="$D/hurricane-TC-[500-500-100]-Float32.raw"
for f in 0 1; do IDX2GPU_FUSED=$f IDX2GPU_DUMP=$T/f$f $B "$F" 500 500 100 f32 1 ${1:--1} 0.000244140625 1.52587890625e-05 | grep -o '"psnr":[0-9.]*'; done
python3 - <<'PY'
import numpy as np
T="/tmp/idx2bench/fcmp"
for i in (0,1):
    a=np.fromfile(T+"/f0.%d.raw"%i,dtype=np.float32).reshape(100,500,500); b=np.fromfile(T+"/f1.%d.raw"%i,dtype=np.float32).reshape(100,500,500)
    d=np.abs(a-b); bad=np.argwhere(d>0)
    print("tol",i,"differ",len(bad),"max",d.max())
    if len(bad):
        for ax,n in zip("zyx",(100,500,500)):
            h=np.bincount(bad[:,"zyx".index(ax)],minlength=n); nz=np.nonzero(h)[0]
            print("  ",ax,"rows with diffs:",len(nz),"first",nz[:12],"last",nz[-6:])
PY
