#!/bin/bash
# one/mb3.sh <mode> <field h|m|n|s> <k> <threads> [rounds]: idx2Bench encode / decode of the reference, a copy of the
# reference (the noise control) and the new build, rotated per round; medians of the best times, speeds vs ref
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; O=/tmp/idx2bench/mb3; mkdir -p $O; rm -f $O/r.jsonl
export OMP_WAIT_POLICY=passive CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
cp -f $S/one/ref/idx2Bench $O/idx2Bench.refcopy
declare -A B=([ref]=$S/one/ref/idx2Bench [copy]=$O/idx2Bench.refcopy [new]=$S/srcone/build-gpucheck/Source/Applications/idx2Bench)
case $2 in
  h) FILE="$D/hurricane-TC-[500-500-100]-Float32.raw";;
  m) FILE="$D/miranda-velocityx-[384-384-256]-Float64.raw";;
  n) FILE="$D/nyx-temperature-[512-512-512]-Float32.raw";;
  s) FILE="$D/scale-T-[1200-1200-98]-Float32.raw";;
esac
uptime
ORDS=("ref copy new" "copy new ref" "new ref copy")
for I in $(seq ${5:-12}); do
  for V in ${ORDS[$((I % 3))]}; do
    ${B[$V]} "$FILE" --ks $3 --threads $4 --reps 5 --modes $1 --tag $V 2>&1 | grep "^@@" | cut -c4- >> $O/r.jsonl
  done
done
uptime
python3 - $O/r.jsonl <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
m = {t: (st.median(r['enc_ms'] for r in rows if r['tag'] == t), st.median(r['dec_ms'] for r in rows if r['tag'] == t)) for t in ('ref', 'copy', 'new')}
for t in ('ref', 'copy', 'new'):
    print('%-5s enc %8.2f ms (speed vs ref %.3f)  dec %8.2f ms (%.3f)  [%d runs]' % (t, m[t][0], m['ref'][0] / m[t][0], m[t][1], m['ref'][1] / m[t][1], sum(r['tag'] == t for r in rows)))
PY
