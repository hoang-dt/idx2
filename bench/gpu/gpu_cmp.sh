#!/bin/bash
# GPU (no-FMA build) vs CPU idx2App from the same tree: decoded arrays and sizes at the same tolerance
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/gcmp; rm -rf $T; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
B=$S/src/build-gpu-nofmad
F="$D/$1"; NAME=$2; FIELD=$3; DIMS="$4 $5 $6"; DT=$7; REL=$8
RNG=$(python3 -c "
import numpy as np; a=np.fromfile('$F',dtype='$DT'); print(repr(float(a.max())-float(a.min())))")
TOL=$(python3 -c "print(repr($RNG*$REL))")
IDX2GPU_DUMP=$T/gpu $B/Source/Cuda/idx2GpuBench "$F" $DIMS $( [ $DT = float64 ] && echo f64 || echo f32 ) 1 -1 $REL | cut -c1-300
IDX2_CHUNK_ZSTD=0 $B/Source/Applications/idx2App --encode "$F" --tolerance $TOL --out_dir $T/c > /dev/null 2>&1
$B/Source/Applications/idx2App --decode $T/c/$NAME/$FIELD.idx2 --in_dir $T/c --out_dir $T --out_file cpu.raw --tolerance $TOL > /dev/null 2>&1
echo "cpu bytes (zstd off): $(du -sb $T/c/$NAME | cut -f1)"
grep -E "brick (sizes|deltas)|bit plane chunk: total" $T/c/$NAME/$FIELD.idx2
python3 -c "
import numpy as np
o=np.fromfile('$F',dtype='$DT').astype(float); g=np.fromfile('$T/gpu.0.raw',dtype='$DT').astype(float); c=np.fromfile('$T/cpu.raw',dtype='$DT').astype(float)
r=o.max()-o.min()
ps=lambda x: 20*np.log10(r/np.sqrt(np.mean((x-o)**2)))
print('psnr gpu %.4f cpu %.4f  max|gpu-cpu| %.3g  identical %s  n diff %d' % (ps(g), ps(c), np.abs(g-c).max(), np.array_equal(g,c), (g!=c).sum()))
"
python3 -c "
import numpy as np
d=[int(x) for x in '$DIMS'.split()]
o=np.fromfile('$F',dtype='$DT').astype(float).reshape(d[2],d[1],d[0]); g=np.fromfile('$T/gpu.0.raw',dtype='$DT').astype(float).reshape(o.shape); c=np.fromfile('$T/cpu.raw',dtype='$DT').astype(float).reshape(o.shape)
eg=(g-o)**2; ec=(c-o)**2
print('mse gpu %.4g cpu %.4g' % (eg.mean(), ec.mean()))
m=8
inner=(slice(m,-m),)*3
print('interior (margin %d) mse gpu %.4g cpu %.4g' % (m, eg[inner].mean(), ec[inner].mean()))
for ax in range(3):
  sg=eg.mean(axis=tuple(a for a in range(3) if a!=ax)); sc=ec.mean(axis=tuple(a for a in range(3) if a!=ax))
  r=sg/np.maximum(sc,1e-300)
  print('axis',2-ax,'ratio gpu/cpu mse per slice: first', np.round(r[:6],2), 'last', np.round(r[-6:],2), 'median', np.round(np.median(r),3))
"
