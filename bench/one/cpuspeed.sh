#!/bin/bash
# one/cpuspeed.sh [rounds] [threads list] [new bin] [ref bin]: encode / decode speed (MB/s, best of 3 reps per run) of the
# new idx2V7Tool vs the reference, interleaved (the order alternates per round), pinned cores (pick_cores.sh),
# OMP_WAIT_POLICY=passive; prints per case the median over rounds of each and new / ref
S=/home/scratch.duongh_ent/idx2bench
N=${1:-4}; THS=${2:-"1 16"}
NEW=${3:-$S/srconecpu/build-gpucheck/Source/Applications/idx2V7Tool}
REF=${4:-$S/one/ref/idx2V7Tool}
D=/tmp/idx2bench/data; W=/tmp/idx2bench/onecpu; mkdir -p $W
export OMP_WAIT_POLICY=passive
uptime
for TH in $THS; do
  read C1 C16 < <(bash $S/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
  [ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
  echo "threads $TH on cpus $CPUS"
  for F in nyx hurricane scale miranda; do
    case $F in
      nyx) A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
      hurricane) A="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
      scale) A="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
      miranda) A="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
    esac
    for E in 1e-2 1e-4 1e-6; do
      : > $W/sp_r.txt; : > $W/sp_n.txt
      for R in $(seq $N); do
        if [ $((R % 2)) = 1 ]; then
          taskset -c $CPUS $REF c $A $E "" $TH 3 >> $W/sp_r.txt
          taskset -c $CPUS $NEW c $A $E "" $TH 3 >> $W/sp_n.txt
        else
          taskset -c $CPUS $NEW c $A $E "" $TH 3 >> $W/sp_n.txt
          taskset -c $CPUS $REF c $A $E "" $TH 3 >> $W/sp_r.txt
        fi
      done
      python3 -I - $W/sp_r.txt $W/sp_n.txt $F $E $TH <<'PY'
import sys, json, statistics as st
r = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
n = [json.loads(l) for l in open(sys.argv[2]) if l.startswith('{')]
re, ne = st.median(x['enc_mbs'] for x in r), st.median(x['enc_mbs'] for x in n)
rd, nd = st.median(x['dec_mbs'] for x in r), st.median(x['dec_mbs'] for x in n)
same = all(a['bytes'] == b['bytes'] for a, b in zip(r, n))
print('%-9s %s %2st enc ref %7.1f new %7.1f x%.3f | dec ref %7.1f new %7.1f x%.3f | bytes %s' % (
    sys.argv[3], sys.argv[4], sys.argv[5], re, ne, ne / re, rd, nd, nd / rd, 'same' if same else 'DIFF'))
PY
    done
  done
done
