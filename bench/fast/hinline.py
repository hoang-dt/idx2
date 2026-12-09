# hinline.py <binary> <perf.data> [srcsubstr,...]: samples per source line of our files, through inline chains
# (the first frame, innermost outwards, in one of the given files)
import subprocess, sys, collections
B, P = sys.argv[1], sys.argv[2]
keys = (sys.argv[3] if len(sys.argv) > 3 else "idx2V7").split(",")
out = subprocess.run(["perf", "script", "-i", P, "-F", "ip,dso"], capture_output=True, text=True).stdout
cnt = collections.Counter()
tot = 0
for l in out.splitlines():
    p = l.split()
    if len(p) < 2:
        continue
    tot += 1
    if B.split("/")[-1] in p[1]:
        cnt[p[0]] += 1
ips = list(cnt)
# PIE binary: perf script ip is the runtime address; get the load offset from perf script -F ip,sym,symoff? use addr2line on file offsets
# perf gives virtual addresses; for PIE, map via --show-mmap-events is complex: use `perf script -F ip,addr` with --no... fall back to
# `perf report --sort srcline` style: ask perf for the dso-relative address
out2 = subprocess.run(["perf", "script", "-i", P, "-F", "ip,dso", "--show-mmap-events"], capture_output=True, text=True).stdout
base = None
for l in out2.splitlines():
    if "PERF_RECORD_MMAP" in l and B.split("/")[-1] in l and "r-xp" in l:
        # [0x55d6c0a2b000(0x...) @ 0x2b000 ...]
        a = l.split("[")[1].split("(")[0]
        off = l.split("@ ")[1].split()[0]
        base = int(a, 16) - int(off, 16)
        break
if base is None:
    base = 0
addrs = ["%x" % (int(ip, 16) - base) for ip in ips]
res = subprocess.run(["addr2line", "-e", B, "-i", "-a"] + addrs, capture_output=True, text=True).stdout.splitlines()
line_of = {}
cur = None
chain = []
def flush():
    if cur is None:
        return
    pick = None
    for fr in chain:
        if any(k in fr for k in keys):
            pick = fr.split("/")[-1].split(" ")[0]
            break
    line_of[cur] = pick or "other"
for l in res:
    if l.startswith("0x"):
        flush()
        cur = l
        chain = []
    else:
        chain.append(l)
flush()
agg = collections.Counter()
for ip, a in zip(ips, addrs):
    agg[line_of.get("0x%016x" % int(a, 16), "other")] += cnt[ip]
for k, v in agg.most_common(int(sys.argv[4]) if len(sys.argv) > 4 else 3000):
    print("%6.2f%% %s" % (100.0 * v / tot, k))
