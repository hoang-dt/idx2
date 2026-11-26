#!/bin/bash
# Feature tests for idx2 v1.1 (run on the bench host). Usage: feature_tests.sh <idx2App> [<idx2App-master>]
X=${1:-/home/scratch.duongh_ent/idx2bench/src/build-marie/Source/Applications/idx2App}
XB=${2:-/home/scratch.duongh_ent/idx2bench/bin/idx2App-base}
T=/tmp/idx2bench/ftest; rm -rf $T; mkdir -p $T
F="/tmp/idx2bench/data/miranda-velocityx-[384-384-256]-Float64.raw"
H="/tmp/idx2bench/data/hurricane-TC-[500-500-100]-Float32.raw"
PY=/usr/bin/python3
cmpf() { # cmpf ref.raw test.raw dtype dims... -> prints psnr / maxerr
  $PY -c "
import numpy as np, sys
a=np.fromfile('$1',dtype='$3').astype(float); b=np.fromfile('$2',dtype='$3').astype(float)
if a.size!=b.size: print('SIZE MISMATCH', a.size, b.size); sys.exit()
d=a-b; r=a.max()-a.min(); m=np.sqrt(np.mean(d*d))
print('psnr %.2f maxerr %.3g' % (20*np.log10(r/m) if m>0 else float('inf'), np.abs(d).max()))"
}
set -e
echo "== 1. full encode/decode (v1.1, f64)"
taskset -c 26-31 $X --encode "$F" --tolerance 1e-4 --out_dir $T/a > /dev/null
taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file full.raw > /dev/null
cmpf "$F" $T/full.raw float64

echo "== 2. coarser decode tolerance (progressive precision)"
for tol in 1e-3 1e-2 1e-1; do
  taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file tol.raw --tolerance $tol | grep -E "total bytes read" | tr -d '\n'
  echo -n "  tol=$tol  "; cmpf "$F" $T/tol.raw float64
done

echo "== 3. region decode (--first/--last) vs crop of full decode"
taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file roi.raw --first 50 100 30 --last 149 179 99 > /dev/null
$PY -c "
import numpy as np
a=np.fromfile('$T/full.raw','float64').reshape(256,384,384)[30:100,100:180,50:150]
b=np.fromfile('$T/roi.raw','float64')
print('roi size ok' if a.size==b.size else 'ROI SIZE MISMATCH', 'maxdiff vs full-decode crop %.3g' % np.abs(a.ravel()-b).max())"

echo "== 4. downsampled decode (--downsampling 1 1 1) vs 2x subsampled original"
taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file ds.raw --downsampling 1 1 1 > /dev/null
$PY -c "
import numpy as np
o=np.fromfile('$F','float64').reshape(256,384,384)[::2,::2,::2]
b=np.fromfile('$T/ds.raw','float64')
print('ds size', b.size, 'expected', o.size)
if b.size==o.size:
  d=o.ravel()-b; r=o.max()-o.min(); print('psnr vs subsampled original %.2f' % (20*np.log10(r/np.sqrt(np.mean(d*d)))))"
taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file ds2.raw --downsampling 2 2 2 > /dev/null
ls -la $T/ds2.raw | awk '{print "ds2 bytes", $5, "expected", 96*96*64*8}'

echo "== 5. parallel decode with region + coarser tolerance"
taskset -c 26-31 $X --decode $T/a/miranda/velocityx.idx2 --in_dir $T/a --out_dir $T --out_file roi_p.raw --first 50 100 30 --last 149 179 99 --threads 6 > /dev/null
cmp $T/roi.raw $T/roi_p.raw && echo "parallel roi == serial roi"

echo "== 6. f32 partial bricks (Hurricane 500x500x100), 5/3 and 9/7"
for w in cdf53 cdf97; do
taskset -c 26-31 $X --encode "$H" --tolerance 0.01 --wavelet $w --out_dir $T/h$w > /dev/null
taskset -c 26-31 $X --decode $T/h$w/hurricane/TC.idx2 --in_dir $T/h$w --out_dir $T --out_file h.raw > /dev/null
echo -n "  $w: "; cmpf "$H" $T/h.raw float32
done

echo "== 7. 2D data (slice 384x384x1, brick 32x32x1)"
$PY -c "
import numpy as np
a=np.fromfile('$F','float64').reshape(256,384,384)[100]
a.tofile('$T/m2d-s-[384-384-1]-Float64.raw')"
taskset -c 26-31 $X --encode "$T/m2d-s-[384-384-1]-Float64.raw" --tolerance 1e-4 --brick_size 32 32 1 --out_dir $T/d2 > /dev/null
taskset -c 26-31 $X --decode $T/d2/m2d/s.idx2 --in_dir $T/d2 --out_dir $T --out_file d2.raw > /dev/null
cmpf "$T/m2d-s-[384-384-1]-Float64.raw" $T/d2.raw float64
du -sb $T/d2/m2d | awk '{print "  bytes", $1}'

echo "== 8. backward compatibility: v1.0 file written by master, decoded by the new binary"
if [ -x "$XB" ]; then
taskset -c 26-31 $XB --encode "$F" --tolerance 1e-4 --out_dir $T/old > /dev/null
taskset -c 26-31 $XB --decode $T/old/miranda/velocityx.idx2 --in_dir $T/old --out_dir $T --out_file old_master.raw > /dev/null
taskset -c 26-31 $X --decode $T/old/miranda/velocityx.idx2 --in_dir $T/old --out_dir $T --out_file old_new.raw > /dev/null
cmp $T/old_master.raw $T/old_new.raw && echo "v1.0 decode identical between master and new binary"
taskset -c 26-31 $X --encode "$F" --tolerance 1e-4 --version 1 0 --out_dir $T/old2 > /dev/null
taskset -c 26-31 $XB --decode $T/old2/miranda/velocityx.idx2 --in_dir $T/old2 --out_dir $T --out_file old2.raw > /dev/null
echo -n "  new binary --version 1 0, decoded by master: "; cmpf "$F" $T/old2.raw float64
fi
echo "ALL_FEATURE_TESTS_DONE"
