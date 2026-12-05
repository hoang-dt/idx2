#!/bin/bash
# Timing benchmark, run sequentially (no other bench jobs) so the numbers do not interfere.
# Single-thread runs are pinned to one core; multi-thread runs get 16 physical cores.
# Usage: [C1=core] [C16=core list] [ONLY="idx2 base szx sz3 sperr mgard tthresh"] [IT=tag prefix of the idx2 runs]
#        [X0=reference idx2 binary (ONLY "base": 1 thread, tag idx2base-1t)] [B=bench dir] run_speed.sh <idx2 binary> [out.jsonl]
# Pick cores whose SMT siblings (N+32 on marie) are idle: a busy sibling slows a codec by 20-40%, and a
# busy core in the 16-thread set stalls idx2's lifting barriers (bench/pick_cores.sh picks idle ones).
S=/home/scratch.duongh_ent/idx2bench
C1=${C1:-20}
C16=${C16:-16-31}
ONLY=${ONLY:-"idx2 szx sz3 sperr mgard tthresh"}
X=${1:-$S/bin/idx2App-final1}
O=${2:-$S/results/speed_final.jsonl}
B=${B:-$S/src/bench}
IT=${IT:-idx2}
F=miranda/velocityx,hurricane/TC,nyx/temperature,scale/T
run() { python3 -I $B/bench.py --fields $F --speed-sweep --out $O "$@" > /dev/null 2>&1; }
want() { [[ " $ONLY " == *" $1 "* ]]; }
# fast codecs: best of 3; slow ones: best of 1-2 (their run times dwarf the noise)
want idx2 && run --codecs idx2 --idx2 $X --tag $IT-1t --core $C1 --reps 3
want base && [ -n "$X0" ] && run --codecs idx2 --idx2 $X0 --tag idx2base-1t --core $C1 --reps 3
want szx && run --codecs szx --tag szx-1t --core $C1 --reps 3
want sz3 && run --codecs sz3 --tag sz3-1t --core $C1 --reps 2
want sperr && run --codecs sperr --tag sperr-1t --core $C1 --reps 1 --threads 1
want mgard && run --codecs mgard --tag mgard-1t --core $C1 --reps 1
want tthresh && run --codecs tthresh --tag tthresh-1t --core $C1 --reps 1 --threads 1
want idx2 && run --codecs idx2 --idx2 $X --tag $IT-16t --core $C16 --reps 3 --threads 16
want szx && run --codecs szx --tag szx-16t --core $C16 --reps 3 --szx-mode 3 --threads 16
want sperr && run --codecs sperr --tag sperr-16t --core $C16 --reps 2 --threads 16
want tthresh && run --codecs tthresh --tag tthresh-16t --core $C16 --reps 1 --threads 16
echo SPEED_DONE
