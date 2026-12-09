#!/bin/bash
# one/all.sh: the merged build (srcone) vs the reference: CPU v7 identity (csame), GPU v7 identity (gsame), CPU <-> GPU
# cross decodes (cross), the idx2App matrix (appmat); log in one/all.log
S=/home/scratch.duongh_ent/idx2bench
{
  echo "== csame $(date +%T)"; bash $S/one/csame.sh
  echo "== gsame $(date +%T)"; bash $S/one/gsame.sh
  echo "== cross $(date +%T)"; bash $S/one/cross.sh
  echo "== appmat $(date +%T)"; bash $S/one/appmat.sh
  echo "== done $(date +%T)"
} > $S/one/all.log 2>&1
