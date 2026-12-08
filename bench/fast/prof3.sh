#!/bin/bash
# prof3.sh <tool> <cases...>: key profile lines (last run) per case
export TAILN=9
bash /home/scratch.duongh_ent/idx2bench/fast/prof2.sh "$@" | grep -E '==|dec ms|enc ms|lift inv|dec units|codec' | sed 's/.*"enc_s"/"enc_s"/'
