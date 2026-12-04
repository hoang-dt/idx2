#!/bin/bash
# Interleaved encoder/decoder A/B: A = a saved baseline binary, B = the current build-gpu.
# usage: encab.sh [save]            -> save the current build-gpu binary as the baseline (bin/idx2GpuBench.base)
#        encab.sh [rounds] [fields] -> A/B table: per field/tolerance bytes (must match for pure speed changes),
#                                      PSNR, median enc/dec GB/s of A and B and the B/A ratios
# env: EB (tolerances), A (baseline binary), REPS (repetitions per run, best of)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
BB=$S/src/build-gpu/Source/Cuda/idx2GpuBench
BA=${A:-$S/bin/idx2GpuBench.base}
if [ "$1" = save ]; then mkdir -p $S/bin; cp $BB $BA; echo "saved $BA"; exit; fi
R=${1:-3}; FL=${2:-"nyx hurricane scale miranda"}
EB=$(echo ${EB:-1e-2:1e-4:1e-6} | tr : " ") # tolerances, colon-separated
O=/tmp/idx2bench/encab; mkdir -p $O; rm -f $O/*.jsonl
for F in $FL; do
  case $F in
    nyx) Ar="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) Ar="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) Ar="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) Ar="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for I in $(seq $R); do
    ORD="A B"; [ $((I % 2)) = 0 ] && ORD="B A" # alternate the order (the second run of a pair is often slower)
    for V in $ORD; do
      if [ $V = A ]; then X=$BA; else X=$BB; fi
      $X $Ar ${REPS:-3} -1 $EB 2>/dev/null | grep '^{' | sed "s#^{#{\"f\":\"$F\",\"v\":\"$V\",#" >> $O/r.jsonl
    done
  done
done
python3 - $O/r.jsonl <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
keys = []
for r in rows:
    k = (r["f"], r["rel_eb"])
    if k not in keys: keys.append(k)
print("%-10s %6s %11s %11s %8s %8s | %6s %6s %6s | %6s %6s %6s" % ("field", "tol", "bytesA", "bytesB", "psnrA", "psnrB", "encA", "encB", "B/A", "decA", "decB", "B/A"))
re, rd = [], []
for k in keys:
    a = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "A"]
    b = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "B"]
    ea, eb = st.median(r["enc_gbs"] for r in a), st.median(r["enc_gbs"] for r in b)
    da, db = st.median(r["dec_gbs"] for r in a), st.median(r["dec_gbs"] for r in b)
    re.append(eb / ea); rd.append(db / da)
    print("%-10s %6.0e %11d %11d %8.3f %8.3f | %6.1f %6.1f %6.3f | %6.1f %6.1f %6.3f%s" % (k[0], k[1], a[0]["bytes"], b[0]["bytes"], a[0]["psnr"], b[0]["psnr"], ea, eb, eb / ea, da, db, db / da,
          "" if a[0]["bytes"] == b[0]["bytes"] else "  BYTES DIFFER"))
print("geomean enc B/A %.3f  dec B/A %.3f  (min enc %.3f)" % (st.geometric_mean(re), st.geometric_mean(rd), min(re)))
PY
