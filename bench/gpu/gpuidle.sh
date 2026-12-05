#!/bin/bash
# gpuidle.sh: exits 0 when GPU 1 (PCI order) has no other compute processes for 3 checks in a row (max ~25 min)
for i in $(seq 300); do
  n=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  if [ "$n" = 0 ]; then c=$((c+1)); else c=0; fi
  [ "${c:-0}" -ge 3 ] && { echo idle; exit 0; }
  sleep 5
done
echo busy; exit 1
