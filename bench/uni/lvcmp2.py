# Per level and subband (XY levels: parities of x, y), the 16^3 regions whose coded coefficients differ
# (excludes the low pass): lvcmp2.py <prefix> "nx,ny,nz;..." f32|f64 tol
import sys, numpy as np
pre, dims, ty, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
dt = np.float64 if ty == 'f64' else np.float32
for L, d in enumerate(dims.split(';')):
    nx, ny, nz = map(int, d.split(','))
    E = np.fromfile('%s.enc.L%d.raw' % (pre, L), dt).reshape(nz, ny, nx).astype(np.float64)
    D = np.fromfile('%s.dec.L%d.raw' % (pre, L), dt).reshape(nz, ny, nx).astype(np.float64)
    for py in (0, 1):
        for px in (0, 1):
            if L < len(dims.split(';')) - 1 and px == 0 and py == 0:
                continue
            e = E[:, py::2, px::2]; dd = D[:, py::2, px::2]
            X = np.abs(e - dd)
            bad = []
            for z in range(0, e.shape[0], 16):
                for y in range(0, e.shape[1], 16):
                    for x in range(0, e.shape[2], 16):
                        m = X[z:z+16, y:y+16, x:x+16].max()
                        if m > 4 * tol:
                            bad.append((x // 16, y // 16, z // 16, m))
            nb = ((e.shape[0] + 15) // 16) * ((e.shape[1] + 15) // 16) * ((e.shape[2] + 15) // 16)
            print('L%d sub x%d y%d: bad units %d of %d %s' % (L, px, py, len(bad), nb, ' '.join('(%d,%d,%d:%.2g)' % b for b in bad[:12])))
