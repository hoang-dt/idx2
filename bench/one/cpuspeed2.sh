#!/bin/bash
# one/cpuspeed2.sh <rounds> <threads> <field:tol,...> [new bin] [ref bin]: per case, decode speed of the same stream
# (dr, best of 5 per run) and encode speed (c, best of 3) new vs ref, interleaved with the order alternating per round,
# pinned cores, OMP_WAIT_POLICY=passive; medians over rounds
S=/home/scratch.duongh_ent/idx2bench
N=$1; TH=$2; CASES=$3
NEW=${4:-$S/srconecpu/build-gpucheck/Source/Applications/idx2V7Tool}
REF=${5:-$S/one/ref/idx2V7Tool}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/onecpu; mkdir -p $W
export OMP_WAIT_POLICY=passive
uptime
read C1 C16 < <(bash $S/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for C in $(echo $CASES | tr , ' '); do
  F=${C%%:*}; E=${C##*:}
  case $F in
    nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  $REF c $A $E $W/s2.bin 1 1 > /dev/null
  : > $W/s2_rd.txt; : > $W/s2_nd.txt; : > $W/s2_re.txt; : > $W/s2_ne.txt
  for R in $(seq $N); do
    if [ $((R % 2)) = 1 ]; then O="REF NEW"; else O="NEW REF"; fi
    for B in $O; do
      if [ $B = REF ]; then X=$REF; P=r; else X=$NEW; P=n; fi
      taskset -c $CPUS $X dr $W/s2.bin $TH 5 >> $W/s2_${P}d.txt
      taskset -c $CPUS $X c $A $E "" $TH 3 >> $W/s2_${P}e.txt
    done
  done
  python3 -I - $W $F $E $TH <<'PY'
import sys, json, statistics as st
W = sys.argv[1]
def m(n, k):
    return st.median(json.loads(l)[k] for l in open(W + '/s2_' + n + '.txt') if l.startswith('{'))
re, ne, rd, nd = m('re', 'enc_mbs'), m('ne', 'enc_mbs'), m('rd', 'dec_mbs'), m('nd', 'dec_mbs')
print('%-9s %s %2st enc ref %7.1f new %7.1f x%.3f | dec(dr) ref %7.1f new %7.1f x%.3f' % (
    sys.argv[2], sys.argv[3], sys.argv[4], re, ne, ne / re, rd, nd, nd / rd))
PY
done
