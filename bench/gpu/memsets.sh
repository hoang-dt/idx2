#!/bin/bash
# memsets.sh <field> <tol>: memsets / memcpys of the last Compress with sizes (from gpu_trace.sh's report)
bash /home/scratch.duongh_ent/idx2bench/gpu_trace.sh $1 $2 > /dev/null 2>&1
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
nsys stats --force-export=true -r cuda_gpu_trace -f csv /tmp/idx2bench/nsys/t.nsys-rep 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
ops=sorted(r,key=lambda x:int(x['Start (ns)']))
st=[i for i,o in enumerate(ops) if 'KMinMax' in o['Name']][-1]
t0=int(ops[st]['Start (ns)'])
for o in ops[st:]:
  n=o['Name']
  if 'KLift3J' in n or 'KRecon' in n or 'KTopTableDec' in n or 'KSepAllInv' in n: break
  if 'mem' in n and float(o['Duration (ns)'])>3000:
    print('%8.1f us dur %7.1f  %s  bytes %s strm %s'%((int(o['Start (ns)'])-t0)/1e3,int(o['Duration (ns)'])/1e3,n,o.get('Bytes (MB)',o.get('Bytes','?')),o.get('Strm','?')))
"
