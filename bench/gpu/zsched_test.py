import random
A, B, G, D, K = -1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971, 1.230174104914001
RING = 16


def extl(x, N):
    a = x[1]
    if N >= 6: return 3 * a - 3 * x[3] + x[5]
    if N >= 4: return 2 * a - x[3]
    return a


def extr(x, N):
    a = x[N - 2]
    if N >= 6: return 3 * a - 3 * x[N - 4] + x[N - 6]
    if N >= 4: return 2 * a - x[N - 4]
    return a


def ref(x, fwd):
    x = list(x); N = len(x)
    def step(q, c):
        for i in range(q, N, 2):
            L = x[i - 1] if i > 0 else extl(x, N)
            R = x[i + 1] if i + 1 < N else extr(x, N)
            x[i] += c * (L + R)
    if fwd:
        step(1, A); step(0, B); step(1, G); step(0, D)
        return [v * (K if i & 1 else 1 / K) for i, v in enumerate(x)]
    x = [v * (1 / K if i & 1 else K) for i, v in enumerate(x)]
    step(0, -D); step(1, -G); step(0, -B); step(1, -A)
    return x


def stream(x, fwd):
    N = len(x)
    Q = [1, 0, 1, 0] if fwd else [0, 1, 0, 1]
    C = [A, B, G, D] if fwd else [-D, -G, -B, -A]
    ring = [None] * RING
    owner = [None] * RING  # which position a slot holds
    nx = list(Q); R = 0; O = 0; out = [None] * N
    def at(p):
        assert owner[p % RING] == p, ("ring overwrite", N, p, owner[p % RING])
        return ring[p % RING]
    def avail(k):
        a = R
        for j in range(k):
            if nx[j] < N: a = min(a, nx[j])
        return a
    def advance():
        nonlocal O
        prog = True
        while prog:
            prog = False
            for k in range(4):
                p = nx[k]
                if p >= N: continue
                av = avail(k)
                need = N if p + 1 >= N else p + 2
                if p == 0: need = max(need, min(N, 6))
                if av < need: continue
                if k > 0 and p >= N - 7 and nx[k - 1] < N: continue
                if p > 0: L = at(p - 1)
                else:
                    a = at(1)
                    L = 3 * a - 3 * at(3) + at(5) if N >= 6 else (2 * a - at(3) if N >= 4 else a)
                if p + 1 < N: Rr = at(p + 1)
                else:
                    a = at(N - 2)
                    Rr = 3 * a - 3 * at(N - 4) + at(N - 6) if N >= 6 else (2 * a - at(N - 4) if N >= 4 else a)
                ring[p % RING] = at(p) + C[k] * (L + Rr)
                nx[k] = p + 2; prog = True
        av = avail(4)
        while O < av:
            v = at(O)
            out[O] = v * (K if O & 1 else 1 / K) if fwd else v
            O += 1
    for k in range(N):
        v = x[k] if fwd else x[k] * (1 / K if k & 1 else K)
        # the slot must be free: the position it holds must be emitted and no longer read
        ring[k % RING] = v; owner[k % RING] = k
        R = k + 1
        advance()
    advance()
    assert O == N, (N, O)
    return out


for N in range(2, 700):
    x = [random.uniform(-1, 1) for _ in range(N)]
    for fwd in (True, False):
        a = ref(x, fwd); b = stream(x, fwd)
        assert a == b, (N, fwd, max(abs(u - v) for u, v in zip(a, b)))
print("ok")
