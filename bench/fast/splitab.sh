#!/bin/bash
# splitab.sh <out jsonl> <tag=idx2Bench[:ENV=v,...]> ...: in-memory encode / decode timing of idx2Bench builds
# (mode cpu7) as in the speed figures (bench/cbench/speed.sh): per round, per field, each build at 1 thread (idlest
# core) and 16 threads (passive, the 16 idlest physical cores, picked before each invocation), the build order rotated
# per round. env: R (rounds, 3), REPS (5), FIELDS (hurricane miranda nyx scale baryon), KS (4,6,8,10,12,16,20),
# TH ("1 16"). Rows: idx2Bench's JSON with "cfg", "round", "cores". Summary: bench/fast/splitab.py <out jsonl>.
B=/home/scratch.duongh_ent/idx2bench
O=$1; shift
R=${R:-3}; REPS=${REPS:-5}; FIELDS=${FIELDS:-"hurricane miranda nyx scale baryon"}; KS=${KS:-4,6,8,10,12,16,20}
TH=${TH:-"1 16"}
D=/tmp/idx2bench/data
CFGS=("$@")
unset OMP_WAIT_POLICY
uptime
for ((RD = 1; RD <= R; RD++)); do
  for F in $FIELDS; do
    case $F in
      nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw";;
      baryon) X="$D/nyx-baryondensity-[512-512-512]-Float32.raw";;
      hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw";;
      scale) X="$D/scale-T-[1200-1200-98]-Float32.raw";;
      miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw";;
    esac
    for ((I = 0; I < ${#CFGS[@]}; I++)); do
      C=${CFGS[$(( (I + RD - 1) % ${#CFGS[@]} ))]}
      TAG=${C%%=*}; REST=${C#*=}; BIN=${REST%%:*}; ENVS=""
      [ "$REST" != "$BIN" ] && ENVS=${REST#*:}
      for T in $TH; do
        read C1 C16 < <(bash $B/srcfig7/bench/pick_cores.sh 2 16 2> /dev/null)
        CS=$C16; POL=passive; [ $T = 1 ] && { CS=$C1; POL=; }
        env ${POL:+OMP_WAIT_POLICY=$POL} ${ENVS//,/ } OMP_NUM_THREADS=$T taskset -c $CS $BIN $X --modes cpu7 --ks $KS \
          --threads $T --reps $REPS --tag $TAG | grep "^@@ " | cut -c4- | \
          sed "s/^{/{\"cfg\":\"$TAG\",\"round\":$RD,\"cores\":\"$CS\",/" >> $O
      done
    done
    echo "$(date +%T) round $RD $F"; uptime
  done
done
wc -l $O
