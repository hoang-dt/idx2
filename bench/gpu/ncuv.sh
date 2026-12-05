#!/bin/bash
# ncu metrics of KLift3F under several env settings: ncuv.sh "<env1>" "<env2>" ...
S=/home/scratch.duongh_ent/idx2bench; D=/tmp/idx2bench/data; T=/tmp/idx2bench/ncu; mkdir -p $T
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PATH=/usr/local/cuda-13.1.0/bin:$PATH
B=$S/src/build-gpu/Source/Cuda/idx2GpuBench
A="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32"
M=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_drain_per_warp_active.pct,smsp__warp_issue_stalled_membar_per_warp_active.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,lts__t_sectors_op_write.sum,lts__average_gcomp_input_sector_success_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed
for E in "$@"; do
  ( [ "$E" != "-" ] && for kv in $(echo $E | tr , " "); do export "$kv"; done
    ncu --kernel-name regex:KLift3F --launch-count 1 --metrics $M --csv $B $A 1 -1 1e-4 2>/dev/null | grep -v "^==" > $T/v.csv )
  echo "== $E"
  python3 - $T/v.csv <<'PY'
import csv, sys
rows = [r for r in csv.reader(open(sys.argv[1])) if r and (r[0] == "ID" or r[0].isdigit())]
h = rows[0]; iN = h.index("Metric Name"); iV = h.index("Metric Value")
for r in rows[1:]:
  if len(r) > iV: print("  %-75s %s" % (r[iN], r[iV]))
PY
done
