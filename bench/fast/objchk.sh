#!/bin/bash
B=${1:-/home/scratch.duongh_ent/idx2bench/bin/idx2V7Tool-srcfast}
objdump -d --no-show-raw-insn $B > /tmp/idx2bench/v7dis.txt
echo "calls to popcount helpers: $(grep -c 'call.*popcount' /tmp/idx2bench/v7dis.txt)"
echo "popcnt instructions: $(grep -c 'popcnt' /tmp/idx2bench/v7dis.txt)"
echo "lzcnt: $(grep -c 'lzcnt' /tmp/idx2bench/v7dis.txt) bsr: $(grep -c '\bbsr' /tmp/idx2bench/v7dis.txt) tzcnt: $(grep -c 'tzcnt' /tmp/idx2bench/v7dis.txt) shlx: $(grep -c 'shlx' /tmp/idx2bench/v7dis.txt)"
grep -B2 'call.*popcount' /tmp/idx2bench/v7dis.txt | head -12
