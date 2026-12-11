#!/bin/bash
# vs.sh <out.jsonl> "<tag>:<idx2Bench>[:modes]" ... : SZx and idx2 builds in one session, in memory (cb_common.h rules).
# Per field and round: 1 thread on the idlest core (picked per invocation), then 16 threads on the 16 idlest cores
# (picked per invocation), the order of the programs rotated per round.
# env: FIELDS (hurricane miranda nyx scale), KS (8,12,16), REPS (3), ROUNDS (2), T1 / T16 (1), SZX (1: time SZx),
#      BIND (close: OMP_PROC_BIND for every program, as bench/cbench/speed.sh's "+close" settings; empty: unbound)
B=/home/scratch.duongh_ent/idx2bench
D=/tmp/idx2bench/data
O=$1; shift
FIELDS=${FIELDS:-"hurricane miranda nyx scale"}; KS=${KS:-8,12,16}; REPS=${REPS:-3}; ROUNDS=${ROUNDS:-2}
T1=${T1:-1}; T16=${T16:-1}; SZX=${SZX:-1}; BIND=${BIND-close}
raw() {
  case $1 in
    hurricane) echo "hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32" ;;
    miranda) echo "miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64" ;;
    nyx) echo "nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32" ;;
    scale) echo "scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32" ;;
  esac
}
cores() { # threads -> core list
  local a b
  read a b < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2> /dev/null)
  [ $1 = 1 ] && echo $a || echo $b
}
run() { # tag threads round cmd...
  local tag=$1 t=$2 rd=$3; shift 3
  local c=$(cores $t)
  local bind=(env -u OMP_PROC_BIND); [ -n "$BIND" ] && bind+=(OMP_PROC_BIND=$BIND)
  "${bind[@]}" OMP_WAIT_POLICY=passive OMP_NUM_THREADS=$t taskset -c $c "$@" 2>/dev/null | grep "^@@ " | cut -c4- \
    | sed "s/^{/{\"run\":\"$tag\",\"round\":$rd,\"cores\":\"$c\",\"bind\":\"$BIND\",/" >> $O
}
echo "{\"session\":\"$(date -Is)\",\"load\":\"$(cut -d' ' -f1-3 /proc/loadavg)\",\"progs\":\"$*\"}" >> $O.info
for RD in $(seq $ROUNDS); do
  for F in $FIELDS; do
    A=($(raw $F)); FILE=$D/${A[0]}; DIMS="${A[1]} ${A[2]} ${A[3]} ${A[4]}"
    PROGS=("$@"); [ $SZX = 1 ] && PROGS+=("szx")
    N=${#PROGS[@]}
    for TH in 1 16; do
      [ $TH = 1 ] && [ $T1 != 1 ] && continue
      [ $TH = 16 ] && [ $T16 != 1 ] && continue
      for ((I = 0; I < N; I++)); do
        P=${PROGS[$(( (I + RD) % N ))]}
        if [ "$P" = szx ]; then
          FM=2; [ $TH = 16 ] && FM=4
          run szx $TH $RD $B/bin/cb_szx $FILE $DIMS --field $F --param eb --values 1e-2,1e-3,1e-4,1e-5 --rel 1 \
            --fast-mode $FM --threads $TH --reps $REPS
        else
          TAG=${P%%:*}; REST=${P#*:}; BIN=${REST%%:*}; MODES=cpu6; [ "$REST" != "$BIN" ] && MODES=${REST#*:}
          run $TAG $TH $RD $BIN $FILE --modes $MODES --ks $KS --threads $TH --reps $REPS --tag $TAG
        fi
      done
    done
    echo "$(date +%T) round $RD $F done" >> $O.info
  done
done
echo VS_DONE >> $O.info
