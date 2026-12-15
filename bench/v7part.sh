#!/bin/bash
# bench/v7part.sh <idx2App> <idx2V7Tool> [fields] [rel tols] [gpu]
# (a field: nyx, hurricane, scale, miranda, or <path to name-field-[nx-ny-nz]-Float32|64.raw>:nx:ny:nz:f32|f64)
# Progressive off (stream v7) partial decoding checks. Per field and tolerance: a v7 stream (idx2V7Tool c, 16 threads),
# then per downsampling (0 0 0, 0 0 1, 1 1 1, 2 2 2, 2 1 0, 12 12 12) the whole volume's part (the reference: at
# 0 0 0 the whole decoder's output) and regions (interior, both corners, one sample) decoded by idx2V7Tool p at 1 and
# 16 threads, each compared bit for bit with the reference's samples ("same"); idx2App --decode with --first /
# --last / --downsampling once per downsampling; the 1 1 1 whole part against the v1.2 decoder's --downsampling 1 1 1
# output (PSNR). With "gpu" (idx2App --decode --gpu, CUDA device GPUDEV, default 1): per downsampling the GPU's whole
# volume part against the CPU's (PSNR) and the GPU's region parts against the CPU's (PSNR >= 110 dB passes: the GPU's
# kernels round differently) and the GPU's whole part (PSNR; equal when the part lifts whole levels too). Ends with
# the counts of "same" (with the GPU parts that pass) and DIFF.
# Data: /tmp/idx2bench/data on marie; work dir $V7PART_DIR (default /tmp/idx2bench/v7part; the streams are reused).
# GPUENC=1: the streams from the GPU encoder (idx2App --encode --progressive 0 --gpu) instead of idx2V7Tool's.
APP=$1; TOOL=$2
FIELDS=${3:-nyx hurricane scale miranda}; TOLS=${4:-1e-2 1e-4}; GPU=${5:-}
D=/tmp/idx2bench/data; T=${V7PART_DIR:-/tmp/idx2bench/v7part}; PY="python3 $(dirname "$0")/v7part.py"
GPUENV="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUDEV:-1}"
mkdir -p $T
NS=0; ND=0
check() { # check <label> <ref raw> <ref json> <part raw> <part json>
  local R; R=$($PY cmp "$2" "$3" "$4" "$5" $TY)
  echo "  $1: $R"
  case $R in same) NS=$((NS + 1));; *) ND=$((ND + 1));; esac
}
for F in $FIELDS; do
  case $F in
    nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; N=(512 512 512); TY=f32; NM=nyx; FD=temperature;;
    hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; N=(500 500 100); TY=f32; NM=hurricane; FD=TC;;
    scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; N=(1200 1200 98); TY=f32; NM=scale; FD=T;;
    miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; N=(384 384 256); TY=f64; NM=miranda; FD=velocityx;;
    *) # <path to name-field-[...]-Type.raw>:nx:ny:nz:f32|f64
      IFS=: read -r IN NX NY NZ TY <<< "$F"; N=($NX $NY $NZ); B=$(basename "$IN"); NM=${B%%-*}; R=${B#*-}; FD=${R%%-*}
      F=$NM-$FD;;
  esac
  X=${N[0]}; Y=${N[1]}; Z=${N[2]}
  REG_mid="$((X / 5)) $((Y / 3)) $((Z / 4)) $((X / 2)) $((2 * Y / 3)) $((Z / 2))"
  REG_c0="0 0 0 40 25 9"
  REG_c1="$((X - 37)) $((Y - 50)) $((Z - 13)) $((X - 1)) $((Y - 1)) $((Z - 1))"
  REG_one="$((X / 2)) $((Y / 2)) $((Z / 2)) $((X / 2)) $((Y / 2)) $((Z / 2))"
  WHOLE="0 0 0 $((X - 1)) $((Y - 1)) $((Z - 1))"
  for E in $TOLS; do
    RANGE=$(python3 -c "import numpy as np; a=np.fromfile('$IN',dtype=np.$( [ $TY = f32 ] && echo float32 || echo float64 )); print(repr(float(a.max())-float(a.min())))")
    TOL=$(python3 -c "print(repr($E*$RANGE))")
    if [ -n "$GPUENC" ]; then # (the GPU encoder's stream: its warps may start inside bricks)
      S=$T/$F$E.g.v7
      if [ ! -f $S ]; then
        $GPUENV $APP --encode "$IN" --tolerance $TOL --progressive 0 --gpu --out_dir $T/genc > /dev/null 2>&1
        cp $T/genc/$NM/$FD.idx2 $S
      fi
    else
      S=$T/$F$E.v7
      [ -f $S ] || [ ! -f /tmp/idx2bench/v7part/$F$E.v7 ] || cp /tmp/idx2bench/v7part/$F$E.v7 $S
      # (a cached stream another build wrote: kept only if this build reads it, e.g. not an older stream format)
      [ -f $S ] && ! $TOOL p $S - 0 0 0 0 0 0 0 0 0 1 1 > /dev/null 2>&1 && rm -f $S
      [ -f $S ] || $TOOL c "$IN" $X $Y $Z $TY $E $S 16 | tail -1
    fi
    echo "== $F $E ($(stat -c %s $S) bytes)"
    for DS in "0 0 0" "0 0 1" "1 1 1" "2 2 2" "2 1 0" "12 12 12"; do
      K=$(echo $DS | tr ' ' '_')
      REF=$T/$F$E-$K-whole.raw
      if [ "$K" = 0_0_0 ]; then
        $TOOL d $S $REF 1 || { echo "  whole decode failed"; ND=$((ND + 1)); continue; }
        echo "{\"from\":[0,0,0],\"dims\":[$X,$Y,$Z],\"strd\":[1,1,1]}" > $REF.json
      else
        $TOOL p $S $REF $WHOLE $DS 1 > $REF.out 2>&1 || { echo "  whole $K failed: $(tail -1 $REF.out)"; ND=$((ND + 1)); continue; }
        $PY json $REF.out > $REF.json
        $TOOL p $S $T/w16.raw $WHOLE $DS 16 > $T/w16.out 2>&1
        $PY json $T/w16.out > $T/w16.json
        check "$K whole 16t" $REF $REF.json $T/w16.raw $T/w16.json
      fi
      GREF=$T/$F$E-$K-gwhole.raw
      if [ -n "$GPU" ]; then
        rm -f $GREF
        $GPUENV $APP --decode $S --gpu --downsampling $DS --out_dir $T --out_file $(basename $GREF) > $T/gw.log 2>&1
        echo "  $K gpu whole vs cpu: $($PY cmp $REF $REF.json $GREF $REF.json $TY psnr) $(grep -i error $T/gw.log | head -1)"
      fi
      for R in mid c0 c1 one; do
        V=REG_$R
        for TH in 1 16; do
          $TOOL p $S $T/p.raw ${!V} $DS $TH > $T/p.out 2>&1 || { echo "  $K $R ${TH}t failed: $(tail -1 $T/p.out)"; ND=$((ND + 1)); continue; }
          $PY json $T/p.out > $T/p.json
          check "$K $R ${TH}t $(cat $T/p.json | tr -d '\n')" $REF $REF.json $T/p.raw $T/p.json
        done
        if [ -n "$GPU" ]; then
          set -- ${!V}
          rm -f $T/pg.raw
          $GPUENV $APP --decode $S --gpu --first $1 $2 $3 --last $4 $5 $6 --downsampling $DS --out_dir $T --out_file pg.raw > $T/pg.log 2>&1
          G1=$($PY cmp $REF $REF.json $T/pg.raw $T/p.json $TY psnr); G2=$($PY cmp $GREF $REF.json $T/pg.raw $T/p.json $TY psnr)
          echo "  $K $R gpu: vs the cpu part $G1, vs the gpu whole part $G2"
          case $G1 in "psnr inf"*|"max |d|"*) NS=$((NS + 1));; psnr*) if python3 -c "import sys; sys.exit(0 if float('${G1#psnr }') >= 110 else 1)"; then NS=$((NS + 1)); else ND=$((ND + 1)); echo "  DIFF (psnr < 110)"; fi;; *) ND=$((ND + 1));; esac
        fi
      done
      # idx2App (CPU): the mid region at this downsampling
      $TOOL p $S - ${REG_mid} $DS 1 > $T/a.out 2>&1; $PY json $T/a.out > $T/a.json
      set -- $REG_mid
      rm -f $T/app.raw
      $APP --decode $S --first $1 $2 $3 --last $4 $5 $6 --downsampling $DS --threads 16 --out_dir $T --out_file app.raw > $T/app.log 2>&1
      check "$K idx2App cpu mid" $REF $REF.json $T/app.raw $T/a.json
    done
    # the 1 1 1 whole part against the v1.2 decoder's downsampled output (the same transform: close values)
    [ -d $T/$F$E-v12 ] || $APP --encode "$IN" --tolerance $TOL --out_dir $T/$F$E-v12 --threads 16 > /dev/null 2>&1
    rm -f $T/v12ds.raw
    $APP --decode $T/$F$E-v12/$NM/$FD.idx2 --downsampling 1 1 1 --threads 16 --out_dir $T --out_file v12ds.raw > /dev/null 2>&1
    if [ -f $T/v12ds.raw ]; then
      echo "  1_1_1 whole vs v1.2 --downsampling 1 1 1: $($PY cmp $T/$F$E-1_1_1-whole.raw $T/$F$E-1_1_1-whole.raw.json $T/v12ds.raw $T/$F$E-1_1_1-whole.raw.json $TY psnr)"
    else
      echo "  1_1_1 whole vs v1.2: no v1.2 decode (encode with the default bricks failed)"
    fi
    echo "  0_0_0 whole vs input: $($PY cmp "$IN" $T/$F$E-0_0_0-whole.raw.json $T/$F$E-0_0_0-whole.raw $T/$F$E-0_0_0-whole.raw.json $TY psnr)"
  done
done
echo "same $NS DIFF $ND"
