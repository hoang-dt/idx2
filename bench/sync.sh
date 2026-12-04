#!/bin/bash
# Sync the idx2 working tree (sources + bench scripts) to the remote bench host over ssh.
# Usage: bench/sync.sh [host] [remote_dir]
H=${1:-marie}
R=${2:-/home/scratch.duongh_ent/idx2bench/src}
cd "$(dirname "$0")/.." || exit 1
tar cz --exclude='Source/Python/nanobind' --exclude='Source/Core/faster' --exclude='*.raw' \
  CMakeLists.txt Source bench | \
  sshpass -p 'unused' ssh -o PreferredAuthentications=publickey -o BatchMode=yes -o ConnectTimeout=15 duongh@$H \
  "bash -c 'true; mkdir -p $R && tar xz -C $R && find $R/bench -name \"*.sh\" -exec sed -i \"s/\r//g\" {} + && echo synced to $R'" 2>&1 | grep -v "limit:\|tcsh"
