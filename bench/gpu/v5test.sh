#!/bin/bash
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
if [ "$1" != nobuild ]; then
cmake --build $S/src/build-gpu -j 32 --target idx2GpuBench > $S/v5build.log 2>&1; echo "build exit $?"
grep -E "error|warning" $S/v5build.log | grep -v "declared but never\|set but never" | head -30
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
EB="${EB:-1e-2 1e-4 1e-6}"
run() {
  for V in 0 1; do
    IDX2GPU_V4=$V $B "$1" $2 $3 $4 $5 ${REPS:-3} -1 $EB | python3 -c '
import sys, json, re
for l in sys.stdin:
    if not l.startswith("{"): print(l.strip()); continue
    j = json.loads(l)
    st = j["stats"]
    m = re.search(r"tables (\d+) model (\d+) symbols (\d+) \((\d+) (?:segs|chains)\) payload (\d+) bytes \(stored (\d+)", st)
    print("%-10s v4=%s eb %.0e bytes %10d psnr %.4f enc %6.1f dec %6.1f | tab %s model %s sym %s segs %s pay %s stored %s" % (sys.argv[1], sys.argv[2], j["rel_eb"], j["bytes"], j["psnr"], j["enc_gbs"], j["dec_gbs"], *m.groups()))
' $6 $V
  done
}
run "$D/nyx-temperature-[512-512-512]-Float32.raw" 512 512 512 f32 nyx
run "$D/hurricane-TC-[500-500-100]-Float32.raw" 500 500 100 f32 hurricane
run "$D/scale-T-[1200-1200-98]-Float32.raw" 1200 1200 98 f32 scale
run "$D/miranda-velocityx-[384-384-256]-Float64.raw" 384 384 256 f64 miranda
