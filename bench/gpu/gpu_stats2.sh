#!/bin/bash
# order-0 bit entropy of the GPU coder output under several context models vs the byte-ANS stage actually used
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 IDX2GPU_STATS=1
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
st() { $B "$1" $2 $3 $4 $5 1 -1 $7 > /tmp/idx2bench/stats.txt 2>&1; echo "== $6 $7: $(grep idx2-gpu /tmp/idx2bench/stats.txt | grep -o '"bpv":[0-9.]*,"psnr":[0-9.]*\|payload [0-9]* bytes (stored [0-9]*')"; python3 - <<'PY'
import math
from collections import defaultdict
rows=[l.split()[1:] for l in open("/tmp/idx2bench/stats.txt") if l.startswith("stat")]
rows=rows[len(rows)//2:]
rows=[(int(L),int(R),int(C),int(o),int(n)) for L,R,C,o,n in rows]
H=lambda p: 0 if p<=0 or p>=1 else -(p*math.log2(p)+(1-p)*math.log2(1-p))
tot=sum(r[4] for r in rows)
def model(key):
    a=defaultdict(lambda:[0,0])
    for L,R,C,o,n in rows:
        k=key(L,R,C); a[k][0]+=o; a[k][1]+=n
    return 100*(1-sum(H(o/n)*n for o,n in a.values())/tot), len(a)
cls=lambda C: "ref" if C==0 else "sign" if C==1 else ("sig%d"%min((C-2)//2,2))
for name,key in [("class",lambda L,R,C:C),("class+top",lambda L,R,C:(C,R==0)),("class+rel",lambda L,R,C:(C,R)),
                 ("class+rel+level",lambda L,R,C:(C,R,L)),("3 streams ref/sig/sign",lambda L,R,C:cls(C)),
                 ("streams x rel(0,1,2+)",lambda L,R,C:(cls(C),min(R,2))),("streams x rel(0..3+)",lambda L,R,C:(cls(C),min(R,3)))]:
    s,k=model(key); print("  %-24s contexts %4d saving %5.1f%%"%(name,k,s))
PY
}
st "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane 0.001
st "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane 0.00001
st "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx 0.01
st "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx 0.0001
st "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale 0.0001
st "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda 0.0001
