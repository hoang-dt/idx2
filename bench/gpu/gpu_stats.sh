#!/bin/bash
# bit statistics of the GPU coder output per (level, top plane, segment class) -> order-0 entropy gain
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_STATS=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
st() { $B "$1" $2 $3 $4 $5 1 -1 $7 > /tmp/idx2bench/stats.txt 2>&1; echo "== $6 $7: $(grep idx2-gpu /tmp/idx2bench/stats.txt | grep -o '"bpv":[0-9.]*,"psnr":[0-9.]*')"; python3 - <<'PY'
import math
rows=[l.split()[1:] for l in open("/tmp/idx2bench/stats.txt") if l.startswith("stat")]
# stats printed twice (warm-up + rep): keep the last half
rows=rows[len(rows)//2:]
H=lambda p: 0 if p<=0 or p>=1 else -(p*math.log2(p)+(1-p)*math.log2(1-p))
tot=0; sav=0; bycls={}
for L,T,C,o,n in rows:
    o=int(o); n=int(n); h=H(o/n)*n; tot+=n; sav+=n-h
    k=("ref" if C=="0" else "sign" if C=="1" else "d%d.p%d"%((int(C)-2)//2,(int(C)-2)%2))+("/top" if T=="1" else "")
    a=bycls.setdefault(k,[0,0,0]); a[0]+=o; a[1]+=n; a[2]+=n-h
print("total bits %d, order-0 saving (per level/top/class) %.1f%%"%(tot,100*sav/tot))
for k,(o,n,s) in sorted(bycls.items(), key=lambda x:-x[1][1]):
    print("  %-12s bits %10d (%5.1f%%) p1 %.3f saving %5.1f%% of class"%(k,n,100*n/tot,o/n,100*s/n))
PY
}
st "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane 0.003
st "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx 0.01
st "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx 0.0001
st "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale 0.001
st "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda 0.001
