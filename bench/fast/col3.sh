#!/bin/bash
# col3.sh [threads]: 3D column decoding vs the all-warps flow (Z first) on the same streams: identical? + speeds
B=/home/scratch.duongh_ent/idx2bench; T=$B/bin/idx2V7Tool-srcfast; D=/tmp/idx2bench/data; W=/tmp/idx2bench/col3; mkdir -p $W
TH=${1:-1}
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=$C16
for C in nyx:8 nyx:16 miranda:8 miranda:16; do
  F=${C%:*}; K=${C#*:}
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  E=$(python3 -I -c "print(repr(2.0**-$K))")
  J=$(OMP_WAIT_POLICY=passive taskset -c $CPUS $T c $X $E $W/s.bin $TH 3 2>/dev/null)
  OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s.bin $W/a.raw $TH
  IDX2V7_NOCOL3D=1 IDX2V7_INVZFIRST=1 OMP_WAIT_POLICY=passive taskset -c $CPUS $T d $W/s.bin $W/b.raw $TH
  cmp -s $W/a.raw $W/b.raw && R=same || R=DIFF
  A=$(OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')
  Bv=$(IDX2V7_NOCOL3D=1 OMP_WAIT_POLICY=passive taskset -c $CPUS $T dr $W/s.bin $TH 5 | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["dec_mbs"])')
  echo "$F k$K ${TH}t col3d vs zfirst: $R | $(echo $J | python3 -I -c 'import sys,json; j=json.load(sys.stdin); print(j["bytes"], j["psnr"])') | dec col3d $A all-warps $Bv MB/s"
done
