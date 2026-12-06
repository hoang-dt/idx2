#!/bin/bash
# Stage times of CPU v6 builds (IDX2V6_PROF=1), interleaved, best of N per stage:
# cpustage.sh "<tag>:<tool>[:ENV=v,ENV2=w]" ... (env KS, FIELDS, TH, N, CORE)
# Prints per point and build: enc units (all levels), rans, total encode stages; dec symbols, recon, total decode stages.
D=/tmp/idx2bench/data; KS=${KS:-"20"}; FL=${FIELDS:-"nyx"}; TH=${TH:-1}; N=${N:-3}; CORE=${CORE:-20}
CPUS=$CORE-$((CORE + TH - 1))
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    OUT=""
    for R in $(seq $N); do
      for B in "$@"; do
        TAG=${B%%:*}; REST=${B#*:}; TOOL=${REST%%:*}; EV=""; [ "$REST" != "$TOOL" ] && EV=$(echo ${REST#*:} | tr ',' ' ')
        P=$(env IDX2V6_PROF=1 $EV taskset -c $CPUS $TOOL c $X $E "" $TH 1 2>&1 >/dev/null | grep -E "^v6 (enc|dec) ms" | tr '\n' '|')
        OUT="$OUT
$TAG|$P"
      done
    done
    python3 -I - "$F k$K" "$OUT" <<'PY'
import sys, re
name, out = sys.argv[1], sys.argv[2]
best = {}
order = []
for line in out.strip().split('\n'):
    tag, rest = line.split('|', 1)
    if tag not in best:
        best[tag] = {}; order.append(tag)
    st = {}
    for part in rest.split('|'):
        m = re.match(r'v6 (enc|dec) ms: (.*)', part.strip())
        if not m: continue
        kind = m.group(1)
        toks = m.group(2).split()
        for i in range(0, len(toks) - 1, 2):
            key = kind + ':' + toks[i]
            st[key] = st.get(key, 0) + float(toks[i + 1])
            st[kind + ':total'] = st.get(kind + ':total', 0) + float(toks[i + 1])
    for k, v in st.items():
        best[tag][k] = min(best[tag].get(k, 9e9), v)
cols = ['enc:units', 'enc:rans', 'enc:total', 'dec:symbols', 'dec:recon', 'dec:total']
print('%s  %s' % (name, '  '.join('%11s' % c for c in cols)))
for t in order:
    print('  %-8s %s' % (t, '  '.join('%11.1f' % best[t].get(c, 0) for c in cols)))
PY
  done
done
