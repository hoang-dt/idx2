# Where two decoded arrays differ from the original: errmap.py <orig> <dec> nx ny nz f32|f64 [block]
# prints the largest per-block max errors (block origin) and the error per z slice band.
import sys, numpy as np
o, d = sys.argv[1], sys.argv[2]
nx, ny, nz = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
dt = np.float64 if sys.argv[6] == 'f64' else np.float32
b = int(sys.argv[7]) if len(sys.argv) > 7 else 16
A = np.fromfile(o, dt).reshape(nz, ny, nx).astype(np.float64)
B = np.fromfile(d, dt).reshape(nz, ny, nx).astype(np.float64)
E = np.abs(A - B)
print('max %.4g at (z,y,x) %s, rmse %.4g' % (E.max(), np.unravel_index(E.argmax(), E.shape), np.sqrt((E ** 2).mean())))
bz, by, bx = (nz + b - 1) // b, (ny + b - 1) // b, (nx + b - 1) // b
M = np.zeros((bz, by, bx))
for z in range(bz):
    for y in range(by):
        for x in range(bx):
            M[z, y, x] = E[z*b:(z+1)*b, y*b:(y+1)*b, x*b:(x+1)*b].max()
idx = np.argsort(M.ravel())[::-1][:20]
for i in idx:
    z, y, x = np.unravel_index(i, M.shape)
    print('block (x,y,z) %4d %4d %4d max %.4g' % (x*b, y*b, z*b, M[z, y, x]))
th = np.median(M) * 20
print('blocks with max > 20x median (%.3g): %d of %d' % (th, (M > th).sum(), M.size))
print('per z band max:', ' '.join('%.2g' % M[z].max() for z in range(bz)))
print('per y band max:', ' '.join('%.2g' % M[:, y].max() for y in range(by)))
print('per x band max:', ' '.join('%.2g' % M[:, :, x].max() for x in range(bx)))
