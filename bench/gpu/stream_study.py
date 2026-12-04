#!/usr/bin/env python3
"""Lossless-stage study on GPU idx2 streams: payload bytes vs order-0 byte entropy per chunk (what a
byte-symbol ANS such as nvCOMP ANS reaches, + ~256 B of table per chunk) and zstd per chunk."""
import glob, math, os, struct, sys
import numpy as np
try:
    import zstandard
except ImportError:
    zstandard = None

HDR = "<IIiiiiiiiiiiiidddd"  # up to the doubles; offsets follow


def payload(b):
    # stream_header: Magic, Version, Dims[3], F64Input, F32Transform, SepAxes, NLevels, Cut, Rounding64, NUnits, NChunks,
    # (pad) RecOffset, Tolerance, Min, Max, TableOffset, PayloadOffset, TableBits, PayloadBits, TotalBytes
    off = 4 * 13
    off = (off + 7) // 8 * 8
    off += 8 * 4
    TableOffset, PayloadOffset, TableBits, PayloadBits, Total = struct.unpack_from("<5Q", b, off)
    return b[PayloadOffset:PayloadOffset + (PayloadBits + 7) // 8], PayloadOffset


def ent0(x):
    c = np.bincount(np.frombuffer(x, dtype=np.uint8), minlength=256)
    p = c[c > 0] / len(x)
    return -(p * np.log2(p)).sum() * len(x) / 8


for fn in sorted(glob.glob(sys.argv[1] + "*.bin")):
    b = open(fn, "rb").read()
    p, po = payload(b)
    res = {}
    for CS in (16384, 65536, 1 << 20):
        e = 0
        for i in range(0, len(p), CS):
            e += min(ent0(p[i:i + CS]) + 160, CS)  # ~160 B of normalized counts per chunk
        res["ans%dk" % (CS // 1024)] = e
    if zstandard:
        for lv in (1, 3, 9):
            z = zstandard.ZstdCompressor(level=lv)
            res["zstd%d" % lv] = sum(len(z.compress(p[i:i + 65536])) for i in range(0, len(p), 65536))
    print("%s total %d payload %d " % (os.path.basename(fn), len(b), len(p)) +
          " ".join("%s=%.0f(%.1f%%)" % (k, v, 100 * (1 - v / len(p))) for k, v in res.items()), flush=True)
