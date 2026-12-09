"""psnr.py <original.raw> <decoded.raw> <f32|f64> [other decoded.raw]: PSNR (value range peak) of the decoded data; with
a second decoded file also the largest |difference| between the two decodes"""
import sys
import numpy as np
t = np.float32 if sys.argv[3] == 'f32' else np.float64
a = np.fromfile(sys.argv[1], dtype=t).astype(np.float64)
b = np.fromfile(sys.argv[2], dtype=t).astype(np.float64)
if a.size != b.size:
    print('SIZE MISMATCH %d %d' % (a.size, b.size))
    sys.exit(1)
r = a.max() - a.min()
mse = np.mean((a - b) ** 2)
out = 'psnr %.2f' % (99.0 if mse == 0 else 20 * np.log10(r) - 10 * np.log10(mse))
if len(sys.argv) > 4:
    c = np.fromfile(sys.argv[4], dtype=t).astype(np.float64)
    out += ' maxdiff(cpu,gpu)/range %.2e' % (np.abs(b - c).max() / r)
print(out)
