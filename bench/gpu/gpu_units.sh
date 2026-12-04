#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gunits; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad
F="$D/nyx-temperature-[512-512-512]-Float32.raw"
IDX2_DUMP_UNITS=$T/cpu_units.txt IDX2_CHUNK_ZSTD=0 $B/Source/Applications/idx2App --encode "$F" --tolerance 18673.05673503875732421875 --out_dir $T/c > /dev/null 2>&1
IDX2GPU_DUMP_SIZES=$T/gpu.sizes $B/Source/Cuda/idx2GpuBench "$F" 512 512 512 f32 0 -1 0.00390625 > /dev/null 2>&1
wc -l $T/cpu_units.txt; ls -la $T/gpu.sizes
python3 - <<'PY'
import numpy as np
T="/tmp/idx2bench/gunits"
NU=32992
g=np.fromfile(T+"/gpu.sizes",dtype=np.uint8)
gs=np.frombuffer(g[:NU*32*4].tobytes(),dtype=np.uint32).reshape(NU,32); ge=g[NU*32*4:]
cpu=np.loadtxt(T+"/cpu_units.txt",dtype=np.int64)
# chunk order: per level, subbands in order (skip 0 except coarsest level 3); level dims and bricks
LD=[512,256,128,64]; nb=[16,8,4,2]; nsub={0:8,1:8,2:8,3:None}
# coarsest subband count from cpu dump
nsc=cpu[cpu[:,0]==3][:,1].max()+1
base=0; ub={}
for L in range(4):
  subs=range(1,8) if L<3 else range(0,nsc)
  for s in subs:
    ub[(L,s)]=base; base+=nb[L]**3
print("units", base)
bad=0; badexp=0; tot=0
for L,s,bx,by,bz,V,bits in cpu:
  u=ub[(L,s)]+bx+by*nb[L]+bz*nb[L]*nb[L]
  tot+=1
  if ge[u]!=V:
    badexp+=1
    if badexp<6: print("exp mismatch L%d s%d b(%d,%d,%d): cpu %d gpu %d"%(L,s,bx,by,bz,V,ge[u]))
  elif gs[u].sum()!=bits:
    bad+=1
    if bad<6: print("bits mismatch L%d s%d b(%d,%d,%d): cpu %d gpu %d"%(L,s,bx,by,bz,bits,gs[u].sum()))
print("units compared",tot,"exp mismatches",badexp,"bit mismatches",bad, "cpu bits", cpu[:,6].sum(), "gpu bits", gs.sum())
PY
