#!/bin/bash
# bg.sh <name> <cmd...>: run <cmd> detached on marie (ssh returns at once); log Z:/idx2bench/one/<name>.log, marker
# one/<name>.done (the exit code). Poll the marker from Windows: until [ -e /z/idx2bench/one/<name>.done ]; do sleep 60; done
N=$1; shift
O=/home/scratch.duongh_ent/idx2bench/one
rm -f $O/$N.done
nohup bash -c '"$@" > '"$O/$N.log"' 2>&1; echo $? > '"$O/$N.done" _ "$@" < /dev/null > /dev/null 2>&1 &
echo started $N
