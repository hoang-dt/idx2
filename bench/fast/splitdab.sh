#!/bin/bash
# splitdab.sh <new idx2V7Tool> <threads> <field:k ...>: decode-only A/B (stream: written by the new tool; OWN=1 below):
# ref (bin/idx2V7Tool-m0f9, master) and new alternated N times (env N, 8), each a `dr` best of 3 with IDX2V7_PROF;
# medians of the decode time and of the warp phase ("decode" in "v7 dec ms"), the new tool's chunk line. OWN=1: each
# tool decodes the stream it wrote (master: 64-warp floor; new: none), i.e. the end-to-end decode change.
B=/home/scratch.duongh_ent/idx2bench
T=$1; TH=$2; shift 2
R=${REF:-$B/bin/idx2V7Tool-m0f9}; N=${N:-8}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/splitdab; mkdir -p $W
for C in "$@"; do
  F=${C%:*}; K=${C#*:}
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    baryon) X="$D/nyx-baryondensity-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 2 16 2>/dev/null)
  CS=$C16; [ $TH = 1 ] && CS=$C1
  OMP_WAIT_POLICY=passive taskset -c $CS $T c $X $E $W/new.bin $TH 1 > /dev/null 2>&1
  if [ "$OWN" = 1 ]; then OMP_WAIT_POLICY=passive taskset -c $CS $R c $X $E $W/ref.bin $TH 1 > /dev/null 2>&1
  else cp $W/new.bin $W/ref.bin; fi
  : > $W/out.txt
  for ((I = 0; I < N; I++)); do
    for P in ref:$R new:$T; do
      read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 1 16 2>/dev/null)
      CS=$C16; [ $TH = 1 ] && CS=$C1
      IDX2V7_PROF=1 OMP_WAIT_POLICY=passive OMP_NUM_THREADS=$TH taskset -c $CS ${P#*:} dr $W/${P%%:*}.bin $TH 3 2>&1 | \
        sed "s/^/${P%%:*} /" >> $W/out.txt
    done
  done
  python3 -I - $W/out.txt "$F k$K ${TH}t" <<'EOF'
import json, re, statistics, sys
d = {"ref": {"dec": [], "warp": []}, "new": {"dec": [], "warp": []}}
chunk = ""
for l in open(sys.argv[1]):
    tag, rest = l.split(" ", 1)
    if rest.startswith("{"):
        d[tag]["dec"].append(json.loads(rest)["dec_s"] * 1e3)
    m = re.search(r"v7 dec ms: .* decode ([0-9.]+)", rest)
    if m:
        d[tag]["warp"].append(float(m.group(1)))
    if tag == "new" and "value chunks" in rest:
        chunk = rest.strip()
md = lambda v: statistics.median(v) if v else float("nan")
r, n = d["ref"], d["new"]
print(f"{sys.argv[2]}: decode ms median ref {md(r['dec']):.2f} new {md(n['dec']):.2f} (x{md(n['dec']) / md(r['dec']):.3f}),"
      f" min ref {min(r['dec']):.2f} new {min(n['dec']):.2f}; warp phase median ref {md(r['warp']):.2f} new {md(n['warp']):.2f}")
print("   ", chunk)
EOF
done
rm -rf $W
