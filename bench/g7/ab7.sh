#!/bin/bash
# g7/ab7.sh [rounds] [fields] [tols]: GPU v6 (A: master build) vs GPU v7 (B: srcg7 build, IDX2GPU_V7=1), interleaved
# rounds (order alternating), medians of enc / dec GB/s, bytes and PSNR of both; env A, B (binaries), REPS, BENV (extra
# env for B, comma-separated VAR=V)
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
BA=${A:-$S/srcmaster/build-gpucheck/Source/Cuda/idx2GpuBench}
BB=${B:-$S/srcg7/build-gpucheck/Source/Cuda/idx2GpuBench}
R=${1:-3}; FL=$(echo ${2:-nyx,hurricane,scale,miranda} | tr , " "); EB=$(echo ${3:-1e-2:1e-4:1e-6} | tr : " ")
BE="IDX2GPU_V7=1 $(echo ${BENV:-} | tr , ' ')"
O=/tmp/idx2bench/ab7; mkdir -p $O; rm -f $O/r.jsonl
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
      if [ $V = A ]; then
        $BA $Ar ${REPS:-3} -1 $EB 2>/dev/null | grep '^{' | sed "s#^{#{\"f\":\"$F\",\"v\":\"$V\",#" >> $O/r.jsonl
      else
        env $BE $BB $Ar ${REPS:-3} -1 $EB 2>/dev/null | grep '^{' | sed "s#^{#{\"f\":\"$F\",\"v\":\"$V\",#" >> $O/r.jsonl
      fi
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
print("%-10s %6s %11s %11s %7s %8s %8s | %6s %6s %6s | %6s %6s %6s" % ("field", "tol", "bytes v6", "bytes v7", "v7/v6", "psnr6", "psnr7", "enc6", "enc7", "7/6", "dec6", "dec7", "7/6"))
re, rd = [], []
for k in keys:
    a = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "A" and "enc_gbs" in r]
    b = [r for r in rows if (r["f"], r["rel_eb"]) == k and r["v"] == "B" and "enc_gbs" in r]
    if not a or not b:
        print(k, "missing", [r.get("error") for r in rows if (r["f"], r["rel_eb"]) == k]); continue
    ea, eb = st.median(r["enc_gbs"] for r in a), st.median(r["enc_gbs"] for r in b)
    da, db = st.median(r["dec_gbs"] for r in a), st.median(r["dec_gbs"] for r in b)
    re.append(eb / ea); rd.append(db / da)
    print("%-10s %6.0e %11d %11d %7.4f %8.3f %8.3f | %6.1f %6.1f %6.3f | %6.1f %6.1f %6.3f" % (k[0], k[1], a[0]["bytes"], b[0]["bytes"], b[0]["bytes"] / a[0]["bytes"], a[0]["psnr"], b[0]["psnr"], ea, eb, eb / ea, da, db, db / da))
print("geomean enc v7/v6 %.3f  dec v7/v6 %.3f  (min enc %.3f, min dec %.3f)" % (st.geometric_mean(re), st.geometric_mean(rd), min(re), min(rd)))
PY
