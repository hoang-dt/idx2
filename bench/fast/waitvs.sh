#!/bin/bash
# waitvs.sh <info file>: wait (up to 20 min) for VS_DONE
for I in $(seq 240); do grep -q VS_DONE $1 && { echo done; exit 0; }; sleep 5; done; echo timeout
