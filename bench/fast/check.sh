#!/bin/bash
# check.sh <idx2V7Tool> [ks] [fields] [threads]: v7 vs v6 (bin/idx2V6Tool-srcfast): bytes, PSNR, times (1 rep)
B=/home/scratch.duongh_ent/idx2bench
T7=$1; KS=${2:-"8 12 16"}; FL=${3:-"hurricane miranda nyx scale"}; TH=${4:-1}
D=/tmp/idx2bench/data
read C1 C16 < <(bash $B/srcfast/bench/pick_cores.sh 2 16 2>/dev/null)
[ $TH = 1 ] && CPUS=$C1 || CPUS=0-63
for F in $FL; do
  case $F in
    nyx) X="$D/nyx-temperature-[512-512-512]-Float32.raw 512 512 512 f32";;
    hurricane) X="$D/hurricane-TC-[500-500-100]-Float32.raw 500 500 100 f32";;
    scale) X="$D/scale-T-[1200-1200-98]-Float32.raw 1200 1200 98 f32";;
    miranda) X="$D/miranda-velocityx-[384-384-256]-Float64.raw 384 384 256 f64";;
  esac
  for K in $KS; do
    E=$(python3 -I -c "print(repr(2.0**-$K))")
    A=$(OMP_WAIT_POLICY=passive taskset -c $CPUS $B/bin/idx2V6Tool-srcfast c $X $E "" $TH 1 2>/dev/null)
    Bv=$(OMP_WAIT_POLICY=passive IDX2V7_PROF=1 taskset -c $CPUS $T7 c $X $E "" $TH 1 2>/tmp/idx2bench/v7prof.txt)
    python3 -I - "$F k$K" "$A" "$Bv" <<'PY'
import sys, json
n, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    a = json.loads(a); b = json.loads(b)
except Exception as e:
    print(n, "ERROR", sys.argv[2][:200], sys.argv[3][:300]); sys.exit()
if "error" in b:
    print(n, "v7 ERROR", b["error"]); sys.exit()
print("%-14s v6 %10d B %8.3f dB enc %7.1f dec %7.1f MB/s | v7 %10d B (%+6.2f%%) %8.3f dB enc %7.1f dec %7.1f MB/s" % (
    n, a["bytes"], a["psnr"], a["enc_mbs"], a["dec_mbs"], b["bytes"], 100 * (b["bytes"] / a["bytes"] - 1), b["psnr"], b["enc_mbs"], b["dec_mbs"]))
PY
    grep "v7 " /tmp/idx2bench/v7prof.txt | sed 's/^/    /'
  done
done
