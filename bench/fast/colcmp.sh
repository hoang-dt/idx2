#!/bin/bash
D=/tmp/idx2bench/data; T=/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast; W=/tmp/idx2bench/colcmp; mkdir -p $W
OMP_WAIT_POLICY=passive $T c "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 0.00390625 $W/s.bin 1 1 > /dev/null
IDX2V7_COLDBG=2 $T d $W/s.bin $W/ok.raw 1
IDX2V7_COLDBG=1 $T d $W/s.bin $W/bad.raw 1
python3 -I - "$W/ok.raw" "$W/bad.raw" <<'PY'
import sys, struct, array
a = array.array('f'); a.frombytes(open(sys.argv[1],'rb').read())
b = array.array('f'); b.frombytes(open(sys.argv[2],'rb').read())
NX, NY, NZ = 500, 500, 100
P = NX * NY
for z in list(range(0, 8)) + list(range(40, 44)) + list(range(92, 100)):
    e = max(abs(a[z*P+i] - b[z*P+i]) for i in range(0, P, 7))
    print("plane %3d max diff %.4g" % (z, e))
# by x / y parity of a middle plane
z = 50
for py in (0, 1):
    for px in (0, 1):
        e = max(abs(a[z*P + y*NX + x] - b[z*P + y*NX + x]) for y in range(py, NY, 2) for x in range(px, NX, 2))
        print("plane 50 parity y%d x%d max diff %.4g" % (py, px, e))
PY
