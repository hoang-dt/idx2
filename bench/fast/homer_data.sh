#!/bin/bash
# on homer: copy the staged fields to /tmp/idx2bench/data
S=/home/scratch.duongh_ent/idx2bench/datastage
mkdir -p /tmp/idx2bench/data
cp $S/*.raw /tmp/idx2bench/data/
ls -la /tmp/idx2bench/data
