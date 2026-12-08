#!/bin/bash
B=/home/scratch.duongh_ent/idx2bench
bash $B/fast/build.sh idx2V7Tool || exit 1
bash $B/fast/refid.sh $B/bin/idx2V7Tool-srcfast "8 16" "hurricane nyx" 1 2>&1 | head -4
bash $B/fast/ffcheck.sh $B/bin/idx2V7Tool-srcfast IDX2V7_FULLFIRST 1 hurricane:8 hurricane:12 hurricane:16 scale:8 scale:12 scale:16 nyx:12 miranda:16
bash $B/fast/ffcheck.sh $B/bin/idx2V7Tool-srcfast IDX2V7_FULLFIRST 16 hurricane:12 scale:16
