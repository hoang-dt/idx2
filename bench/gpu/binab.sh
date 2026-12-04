#!/bin/bash
# Interleaved A/B of two binaries (BINA default idx2GpuBench.base, BINB the build) and env settings: envab.sh "<envA>" "<envB>" [rounds] [fields]
# env strings: VAR=v,VAR2=w ("-" = none); EB: tolerances (colon-separated), REPS: repetitions per run (best of)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export PATH=/usr/local/cuda-13.1.0/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
BA=${BINA:-$S/idx2GpuBench.base}; BB=${BINB:-$S/src/build-gpu/Source/Cuda/idx2GpuBench}
R=${3:-3}; FL=${4:-"nyx hurricane scale miranda"}
EB=$(echo ${EB:-1e-2:1e-4:1e-6} | tr : " ")
O=/tmp/idx2bench/envab; mkdir -p $O; rm -f $O/r.jsonl
for F in $FL; do
  case $F in
    nyx) Ar="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) Ar="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) Ar="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) Ar="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for I in $(seq $R); do
    ORD="A B"; [ $((I % 2)) = 0 ] && ORD="B A"
    for V in $ORD; do
      if [ $V = A ]; then E=$1; B=$BA; else E=$2; B=$BB; fi
      ( [ "$E" != "-" ] && for kv in $(echo $E | tr , " "); do export "$kv"; done
        $B $Ar ${REPS:-3} -1 $EB 2>/dev/null | grep '^{' | sed "s#^{#{\"f\":\"$F\",\"v\":\"$V\",#" >> $O/r.jsonl )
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
print("%-10s %6s %11s %11s | %6s %6s %6s | %6s %6s %6s" % ("field", "tol", "bytesA", "bytesB", "encA", "encB", "B/A", "decA", "decB", "B/A"))
re = []
for k in keys:
    a = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "A"]
    b = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "B"]
    ea, eb = st.median(r["enc_gbs"] for r in a), st.median(r["enc_gbs"] for r in b)
    da, db = st.median(r["dec_gbs"] for r in a), st.median(r["dec_gbs"] for r in b)
    re.append(eb / ea)
    print("%-10s %6.0e %11d %11d | %6.1f %6.1f %6.3f | %6.1f %6.1f %6.3f%s" % (k[0], k[1], a[0]["bytes"], b[0]["bytes"], ea, eb, eb / ea, da, db, db / da, "  BYTES DIFFER" if a[0]["bytes"] != b[0]["bytes"] else ""))
print("geomean enc B/A %.3f (min %.3f)" % (st.geometric_mean(re), min(re)))
PY
