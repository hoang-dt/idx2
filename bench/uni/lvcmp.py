# Compare per-level coefficient dumps (IDX2V6_DUMPL): lvcmp.py <prefix> <levels> nx0 ny0 nz0 f32|f64 tol
# For each level: encoder coefficients vs decoded ones; the largest differences and where they are (dims of level L
# from the dump size: pass the dims of every level as "nx,ny,nz;nx,ny,nz;...").
import sys, numpy as np
pre, dims, ty, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
dt = np.float64 if ty == 'f64' else np.float32
for L, d in enumerate(dims.split(';')):
    nx, ny, nz = map(int, d.split(','))
    try:
        E = np.fromfile('%s.enc.L%d.raw' % (pre, L), dt).reshape(nz, ny, nx).astype(np.float64)
        D = np.fromfile('%s.dec.L%d.raw' % (pre, L), dt).reshape(nz, ny, nx).astype(np.float64)
    except Exception as ex:
        print(L, ex); continue
    X = np.abs(E - D)
    i = np.unravel_index(X.argmax(), X.shape)
    big = X > 4 * tol
    print('L%d dims %s: max diff %.4g at (z,y,x) %s enc %.5g dec %.5g; > 4 tol: %d of %d' % (L, d, X.max(), i, E[i], D[i], big.sum(), X.size))
    if big.sum():
        zz, yy, xx = np.nonzero(big)
        for par in [(xx, 'x'), (yy, 'y'), (zz, 'z')]:
            v = par[0]
            print('   %s parity even %d odd %d; min %d max %d' % (par[1], (v % 2 == 0).sum(), (v % 2 == 1).sum(), v.min(), v.max()))
        for k in range(min(8, len(xx))):
            print('   at x %d y %d z %d enc %.5g dec %.5g' % (xx[k], yy[k], zz[k], E[zz[k], yy[k], xx[k]], D[zz[k], yy[k], xx[k]]))
