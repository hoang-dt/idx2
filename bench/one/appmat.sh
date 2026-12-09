#!/bin/bash
# one/appmat.sh [fields] [rel tols]: idx2App matrix, new build (srcone) vs the reference (one/ref):
#  progressive on (v1.2): CPU and GPU encodes byte-identical to the reference's (every file), CPU and GPU decodes
#    identical to the reference's, cross decodes (CPU files on the GPU, GPU files on the CPU) PSNR;
#  progressive off (v7): CPU and GPU encodes, each decoded on the CPU and the GPU (PSNR, CPU vs GPU decode);
#    the reference's v6 file refused cleanly by the new decoders.
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/appmat
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
R=$S/one/ref/idx2App; N=${NEWAPP:-$S/srcone/build-gpucheck/Source/Applications/idx2App}
TH="--threads 16"
for F in ${1:-nyx hurricane scale miranda}; do
  case $F in
    nyx) IN="$D/nyx-temperature-[512-512-512]-Float32.raw"; NM=nyx; FD=temperature; TY=f32;;
    hurricane) IN="$D/hurricane-TC-[500-500-100]-Float32.raw"; NM=hurricane; FD=TC; TY=f32;;
    scale) IN="$D/scale-T-[1200-1200-98]-Float32.raw"; NM=scale; FD=T; TY=f32;;
    miranda) IN="$D/miranda-velocityx-[384-384-256]-Float64.raw"; NM=miranda; FD=velocityx; TY=f64;;
  esac
  RANGE=$(python3 -c "import numpy as np; a=np.fromfile('$IN',dtype=np.float32 if '$TY'=='f32' else np.float64); print(repr(float(a.max())-float(a.min())))")
  for E in ${2:-1e-2 1e-4 1e-6}; do
    TOL=$(python3 -c "print(repr($E*$RANGE))")
    rm -rf $T; mkdir -p $T/{rc,nc,rg,ng,o}
    L="$F $E:"
    # ---- progressive on ----
    $R --encode "$IN" --tolerance $TOL --out_dir $T/rc $TH > $T/o/rc.log 2>&1
    $N --encode "$IN" --tolerance $TOL --out_dir $T/nc $TH > $T/o/nc.log 2>&1
    $R --encode "$IN" --tolerance $TOL --out_dir $T/rg --gpu > $T/o/rg.log 2>&1
    $N --encode "$IN" --tolerance $TOL --out_dir $T/ng --gpu > $T/o/ng.log 2>&1
    if diff -rq $T/rc $T/nc > /dev/null; then L="$L v12cpu-files same"; else L="$L v12cpu-files DIFF($(diff -rq $T/rc $T/nc | wc -l))"; fi
    if diff -rq $T/rg $T/ng > /dev/null; then L="$L, v12gpu-files same"; else L="$L, v12gpu-files DIFF($(diff -rq $T/rg $T/ng | wc -l))"; fi
    $R --decode $T/rc/$NM/$FD.idx2 --out_dir $T/o --out_file rcc.raw $TH > /dev/null 2>&1
    $N --decode $T/nc/$NM/$FD.idx2 --out_dir $T/o --out_file ncc.raw $TH > /dev/null 2>&1
    $R --decode $T/rg/$NM/$FD.idx2 --out_dir $T/o --out_file rgg.raw --gpu > /dev/null 2>&1
    $N --decode $T/ng/$NM/$FD.idx2 --out_dir $T/o --out_file ngg.raw --gpu > /dev/null 2>&1
    $N --decode $T/ng/$NM/$FD.idx2 --out_dir $T/o --out_file ngc.raw $TH > /dev/null 2>&1
    $N --decode $T/nc/$NM/$FD.idx2 --out_dir $T/o --out_file ncg.raw --gpu > /dev/null 2>&1
    cmp -s $T/o/rcc.raw $T/o/ncc.raw && L="$L, cpu-dec same" || L="$L, cpu-dec DIFF"
    cmp -s $T/o/rgg.raw $T/o/ngg.raw && L="$L, gpu-dec same" || L="$L, gpu-dec DIFF"
    L="$L | x: cpu files on gpu $(python3 $S/one/psnr.py "$IN" $T/o/ncg.raw $TY $T/o/ncc.raw), gpu files on cpu $(python3 $S/one/psnr.py "$IN" $T/o/ngc.raw $TY $T/o/ngg.raw)"
    echo "$L"
    # ---- progressive off ----
    L="$F $E: v7"
    $N --encode "$IN" --tolerance $TOL --out_dir $T/nc --progressive 0 $TH > $T/o/n7c.log 2>&1
    cp $T/nc/$NM/$FD.idx2 $T/o/c7.idx2
    $N --encode "$IN" --tolerance $TOL --out_dir $T/ng --progressive 0 --gpu > $T/o/n7g.log 2>&1
    cp $T/ng/$NM/$FD.idx2 $T/o/g7.idx2
    L="$L cpu $(stat -c %s $T/o/c7.idx2) B, gpu $(stat -c %s $T/o/g7.idx2) B"
    for SRC in c7 g7; do
      $N --decode $T/o/$SRC.idx2 --out_dir $T/o --out_file ${SRC}c.raw $TH > $T/o/${SRC}c.log 2>&1 || L="$L [cpu dec of $SRC failed: $(tail -1 $T/o/${SRC}c.log)]"
      $N --decode $T/o/$SRC.idx2 --out_dir $T/o --out_file ${SRC}g.raw --gpu > $T/o/${SRC}g.log 2>&1 || L="$L [gpu dec of $SRC failed: $(tail -1 $T/o/${SRC}g.log)]"
      L="$L | $SRC: $(python3 $S/one/psnr.py "$IN" $T/o/${SRC}c.raw $TY $T/o/${SRC}g.raw)"
    done
    echo "$L"
    # ---- a v6 file (the reference) is refused ----
    $R --encode "$IN" --tolerance $TOL --out_dir $T/rc --progressive 0 $TH > /dev/null 2>&1
    $N --decode $T/rc/$NM/$FD.idx2 --out_dir $T/o --out_file v6c.raw $TH > $T/o/v6c.log 2>&1; RC=$?
    $N --decode $T/rc/$NM/$FD.idx2 --out_dir $T/o --out_file v6g.raw --gpu > $T/o/v6g.log 2>&1; RG=$?
    echo "$F $E: v6 file -> cpu rc $RC ($(tail -1 $T/o/v6c.log)), gpu rc $RG ($(tail -1 $T/o/v6g.log))"
  done
done
