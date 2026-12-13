#!/bin/bash
# bench/v7parttime.sh <idx2App> <idx2V7Tool> [fields] [rel tols] [cpu|gpu|both] [reps]
# Decode times of parts of v7 streams (made by bench/v7part.sh in /tmp/idx2bench/v7part, else encoded here): the
# whole volume, the central eighth (half of each axis), a central 64^3 box, the whole volume at downsampling 1 1 1 and
# 2 2 2, the central eighth at 1 1 1. CPU: idx2V7Tool p (best of reps) at 1 and 16 threads; GPU: idx2App --decode
# --gpu with IDX2GPU_V7REPS (best of reps, device stream to device grid; CUDA device GPUDEV, default 1). One line per
# field / tolerance / case: ms and the ratio to the whole decoding.
APP=$1; TOOL=$2
FIELDS=${3:-nyx hurricane scale miranda}; TOLS=${4:-1e-2 1e-4 1e-6}; MODE=${5:-both}; REPS=${6:-7}
# Env: V7PART_STREAMS (the streams' directory), PIN (e.g. "taskset -c 32-47" for the CPU decodes).
D=/tmp/idx2bench/data; T=${V7PART_STREAMS:-/tmp/idx2bench/v7part}; O=/tmp/idx2bench/v7parttime
mkdir -p $T $O
GPUENV="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUDEV:-1} IDX2GPU_V7REPS=$REPS"
for F in $FIELDS; do
  case $F in
    nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; N=(512 512 512); TY=f32;;
    hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; N=(500 500 100); TY=f32;;
    scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; N=(1200 1200 98); TY=f32;;
    miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; N=(384 384 256); TY=f64;;
  esac
  X=${N[0]}; Y=${N[1]}; Z=${N[2]}
  M=64; MZ=$((Z < 64 ? Z : 64))
  CASES=("whole|0 0 0 $((X - 1)) $((Y - 1)) $((Z - 1))|0 0 0"
         "eighth|$((X / 4)) $((Y / 4)) $((Z / 4)) $((3 * X / 4 - 1)) $((3 * Y / 4 - 1)) $((3 * Z / 4 - 1))|0 0 0"
         "box64|$((X / 2 - M / 2)) $((Y / 2 - M / 2)) $((Z / 2 - MZ / 2)) $((X / 2 + M / 2 - 1)) $((Y / 2 + M / 2 - 1)) $((Z / 2 + MZ / 2 - 1))|0 0 0"
         "ds111|0 0 0 $((X - 1)) $((Y - 1)) $((Z - 1))|1 1 1"
         "ds222|0 0 0 $((X - 1)) $((Y - 1)) $((Z - 1))|2 2 2"
         "eighth+ds111|$((X / 4)) $((Y / 4)) $((Z / 4)) $((3 * X / 4 - 1)) $((3 * Y / 4 - 1)) $((3 * Z / 4 - 1))|1 1 1")
  for E in $TOLS; do
    S=$T/$F$E.v7
    [ -f $S ] || $TOOL c "$IN" $X $Y $Z $TY $E $S 16 > /dev/null
    for TH in 1 16 gpu; do
      case $MODE in cpu) [ $TH = gpu ] && continue;; gpu) [ $TH = gpu ] || continue;; esac
      W=""
      for C in "${CASES[@]}"; do
        IFS='|' read -r NAME BOX DS <<< "$C"
        if [ $TH = gpu ]; then
          set -- $BOX
          MS=$($GPUENV $APP --decode $S --gpu --first $1 $2 $3 --last $4 $5 $6 --downsampling $DS --out_dir $O --out_file g.raw 2>&1 |
               grep "gpu v7 decode" | awk '{print $5}')
          WARPS=$($GPUENV IDX2GPU_HOSTT=1 IDX2GPU_V7REPS= $APP --decode $S --gpu --first $1 $2 $3 --last $4 $5 $6 --downsampling $DS \
               --out_dir $O --out_file g.raw 2>&1 | awk '/v7 part: [0-9]+ of/ {w = $3 "/" $5} /v7 part: output level box/ {p = ($NF == "boxes") ? ",boxes" : ",whole-levels"} END {print w p}')
        else
          MS=$($PIN $TOOL p $S - $BOX $DS $TH $REPS | python3 -c "import json,sys; print('%.3f' % (1e3 * json.loads(sys.stdin.read())['dec_s']))")
          WARPS=$(IDX2V7_PROF=1 $TOOL p $S - $BOX $DS 1 1 2>&1 | grep "v7 dec part:" | awk '{print $4 "/" $6}')
        fi
        [ -z "$W" ] && W=$MS
        printf "%-10s %-5s %-4s %-13s %9s ms  x%.3f  warps %s\n" $F $E $TH $NAME $MS $(python3 -c "print($MS / $W)") "${WARPS:-all}"
      done
    done
  done
done
