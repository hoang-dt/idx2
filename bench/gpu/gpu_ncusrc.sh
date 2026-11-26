#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
K=${1:-KDecode}; SK=${2:-3}
ncu --kernel-name regex:$K --launch-skip $SK --launch-count 1 --section SourceCounters --section WarpStateStats -o $T/s --force-overwrite $B "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 1 -1 1e-4 > /dev/null 2>&1
ncu -i $T/s.ncu-rep --page source --csv --print-source cuda 2>/dev/null > $T/src.csv
python3 - <<'PY'
import csv
rows=list(csv.reader(open("/tmp/idx2bench/ncu/src.csv")))
h=rows[0]
# find columns
def col(name):
    for i,c in enumerate(h):
        if c.strip().lower()==name.lower(): return i
    return None
ci=[i for i,c in enumerate(h) if "Warp Stall Sampling (All" in c]
li=col("#") or 0; si=col("Source")
print(h[:6], ci)
data=[]
for r in rows[1:]:
    try: v=float(r[ci[0]]) if ci else 0
    except: continue
    data.append((v,r[li],r[si][:110] if si is not None else ""))
tot=sum(d[0] for d in data) or 1
for v,l,src in sorted(data,reverse=True)[:30]: print("%5.1f%% %5s %s"%(100*v/tot,l,src))
PY
