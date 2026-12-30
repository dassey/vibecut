import numpy as np

BAND = 5.0
THIN = 0.5
SCALE = 1.5
STRENGTH = 300.0
POWER = 3.0
FLOOR = 0.02


class Rows:

    def __init__(self, i, j, w, n):
        src, dst, ww = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([w, w])
        key = src * np.int64(n) + dst
        o = np.argsort(key, kind="stable")
        key, ww = key[o], ww[o]
        at = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
        self.w = np.add.reduceat(ww, at) if len(at) else ww
        key = key[at]
        self.src, self.dst = key // n, key % n
        self.n = n
        self.diag = np.bincount(self.src, weights=self.w, minlength=n)

    def off(self, x):
        if x.ndim == 1:
            return np.bincount(self.src, weights=self.w * x[self.dst], minlength=self.n)
        return np.stack([np.bincount(self.src, weights=self.w * x[self.dst, c], minlength=self.n)
                         for c in range(x.shape[1])], 1)


def pcg(mul, diag, b, x, tol=1e-6, most=3000):
    one = b.ndim == 1
    if one:
        b, x = b[:, None], x[:, None]
    d = 1.0 / np.maximum(diag, 1e-300)[:, None]
    x = x.copy()
    r = b - mul(x)
    z = d * r
    p = z.copy()
    rz = (r * z).sum(0)
    stop = tol * tol * np.maximum((b * d * b).sum(0), 1e-300)
    for _ in range(most):
        if (rz <= stop).all():
            break
        Ap = mul(p)
        a = rz / np.maximum((p * Ap).sum(0), 1e-300)
        a = np.where(rz <= stop, 0.0, a)
        x += a * p
        r -= a * Ap
        z = d * r
        new = (r * z).sum(0)
        p = z + p * (new / np.maximum(rz, 1e-300))
        rz = new
    return x[:, 0] if one else x


def cot_edges(V, T, g=None):
    I, J, W = [], [], []
    for k in range(3):
        a, b, c = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = V[b] - V[a], V[c] - V[a]
        w = 0.5 * (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14)
        w = np.clip(w, 1e-3, 1e3)
        I.append(b)
        J.append(c)
        W.append(w if g is None else w * g)
    return np.concatenate(I), np.concatenate(J), np.concatenate(W)


def tri_area(V, T):
    return 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def adjacency(T, n):
    a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
    f = np.repeat(np.arange(len(T)), 3)
    key = np.minimum(a, b) * np.int64(n) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    k, f = key[o], f[o]
    s = np.flatnonzero(k[1:] == k[:-1])
    return np.stack([f[s], f[s + 1]], 1), np.stack([k[s] // n, k[s] % n], 1)


def face_distance(seed, pairs, w, n, limit):
    D = np.full(n, np.inf)
    D[seed] = 0.0
    a, b = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
    ww = np.concatenate([w, w])
    o = np.argsort(a, kind="stable")
    b, ww = b[o], ww[o]
    at = np.searchsorted(a[o], np.arange(n + 1))
    F = np.unique(seed)
    while len(F):
        cnt = at[F + 1] - at[F]
        tot = int(cnt.sum())
        if not tot:
            break
        pos = np.repeat(at[F], cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        to, cand = b[pos], np.repeat(D[F], cnt) + ww[pos]
        ok = (cand < D[to]) & (cand <= limit)
        to, cand = to[ok], cand[ok]
        if not len(to):
            break
        np.minimum.at(D, to, cand)
        F = np.unique(to)
    return D


def crease_depth(V, T, scale):
    n = len(V)
    m = np.bincount(T.ravel(), weights=np.repeat(tri_area(V, T) / 3.0, 3), minlength=n)
    m = np.maximum(m, 1e-12 * max(float(m.max()), 1e-30))
    K = Rows(*cot_edges(V, T), n)
    t = 0.5 * scale * scale
    dg = m + t * K.diag
    c0 = V.mean(0)
    X0 = V - c0
    X = pcg(lambda x: dg[:, None] * x - t * K.off(x), dg, m[:, None] * X0, X0, tol=1e-5, most=400)
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), weights=np.repeat(fn[:, a], 3), minlength=n)
                  for a in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
    return ((X - X0) * N).sum(1) / scale


def _spread_max(val, i, j, rounds):
    val = val.copy()
    for _ in range(rounds):
        m = np.maximum(val[i], val[j])
        np.maximum.at(val, i, m)
        np.maximum.at(val, j, m)
    return val


def part_fields(V, T, L, band=BAND, scale=SCALE, strength=STRENGTH, power=POWER):
    n = len(V)
    pairs, ev = adjacency(T, n)
    cross = L[pairs[:, 0]] != L[pairs[:, 1]]
    if not cross.any():
        return None
    h = float(np.linalg.norm(V[ev[:, 0]] - V[ev[:, 1]], axis=1).mean())
    cen = V[T].mean(1)
    pw = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1)
    W, S = band * h, scale * h
    D = face_distance(np.unique(pairs[cross]), pairs, pw, len(T), 2.0 * W + 4.0 * S)

    near = np.isfinite(D)
    same = ~cross & near[pairs[:, 0]] & near[pairs[:, 1]]
    mid = _spread_max(np.where(near, D, 2.0 * W), pairs[same, 0], pairs[same, 1],
                      int(np.ceil(2.0 * band)))
    free = near & (D < np.minimum(W, THIN * mid))

    ctx = np.flatnonzero(near & (D < W + 4.0 * S))
    cv, ci = np.unique(T[ctx], return_inverse=True)
    dep = np.full(n, np.nan)
    dep[cv] = crease_depth(V[cv], ci.reshape(-1, 3), S)

    K = int(L.max()) + 1
    bf = np.flatnonzero(near & (D < W + 2.0 * h))
    pos = np.full(len(T), -1)
    pos[bf] = np.arange(len(bf))
    pb = pos[pairs]
    pb = pb[(pb >= 0).all(1)]
    fk = np.unique(np.concatenate([bf_i * np.int64(K) + lab for bf_i, lab in
                                   ((np.arange(len(bf)), L[bf]),)]))
    for _ in range(int(np.ceil(2.4 * band)) + 2):
        f, k = fk // K, fk % K
        o = np.argsort(np.concatenate([pb[:, 0], pb[:, 1]]), kind="stable")
        a = np.concatenate([pb[:, 0], pb[:, 1]])[o]
        b = np.concatenate([pb[:, 1], pb[:, 0]])[o]
        at = np.searchsorted(a, np.arange(len(bf) + 1))
        cnt = at[f + 1] - at[f]
        tot = int(cnt.sum())
        p = np.repeat(at[f], cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        new = np.unique(np.concatenate([fk, b[p] * np.int64(K) + np.repeat(k, cnt)]))
        if len(new) == len(fk):
            break
        fk = new
    f, k = fk // K, fk % K
    Tk = T[bf[f]]

    c = np.maximum(np.nan_to_num(dep, nan=0.0), 0.0)
    eb = np.unique(np.sort(np.concatenate([T[bf][:, [0, 1]], T[bf][:, [1, 2]],
                                           T[bf][:, [2, 0]]]), 1), axis=0)
    ref = np.maximum(_spread_max(c, eb[:, 0], eb[:, 1], int(np.ceil(band))), FLOOR)
    rho = 1.0 + strength * np.clip(c / ref, 0.0, 1.0) ** power
    g = 1.0 / rho[Tk].mean(1)

    vk = Tk * np.int64(K) + k[:, None]
    key, inv = np.unique(vk, return_inverse=True)
    inv = inv.reshape(-1, 3)
    vert, part = key // K, key % K

    held = ~free
    hv, hl = T[held].ravel(), np.repeat(L[held], 3)
    lo = np.full(n, K, dtype=np.int64)
    hi = np.full(n, -1, dtype=np.int64)
    np.minimum.at(lo, hv, hl)
    np.maximum.at(hi, hv, hl)
    fix = (hi[vert] >= 0) & (lo[vert] == hi[vert])
    U = np.where(fix, (hi[vert] == part).astype(np.float64), 0.0)
    start = np.zeros(len(key))
    vl = np.full(n, -1)
    vl[T.ravel()] = np.repeat(L, 3)
    start[:] = vl[vert] == part
    A = Rows(*cot_edges(V[vert], inv, g), len(key))
    fr = ~fix
    dg = np.where(fr, A.diag, 1.0)

    def mul(x):
        y = x * fr[:, None]
        return np.where(fr[:, None], dg[:, None] * y - A.off(y), x)

    rhs = np.where(fr, A.off(U), U)
    x = pcg(mul, dg, rhs[:, None], np.where(fix, U, start)[:, None], tol=1e-6)[:, 0]
    return dict(faces=bf, key=key, val=np.clip(x, 0.0, 1.0), K=K, depth=dep, h=h, pairs=pairs, ev=ev)


def embed(V, T, L, fld):
    K, bf = fld["K"], fld["faces"]
    vert, part = fld["key"] // K, fld["key"] % K
    val = fld["val"] + part * 1e-9
    at = np.searchsorted(vert, np.arange(len(V) + 1))
    has = at[1:] > at[:-1]
    top = np.full(len(V), -1)
    o = np.lexsort((val, vert))
    top[vert[o][at[1:][has] - 1]] = part[o][at[1:][has] - 1]
    t3 = top[T[bf]]
    mixed = (t3 != t3[:, :1]).any(1)
    L2 = L.copy()
    L2[bf[~mixed]] = t3[~mixed, 0]
    mf = bf[mixed]

    base = len(V)
    pts, seen = [], {}
    vals = {}

    def numbers(v):
        r = vals.get(v)
        if r is None:
            s, e = at[v], at[v + 1]
            r = vals[v] = dict(zip(part[s:e].tolist(), val[s:e].tolist()))
        return r

    def crossings(i, j):
        a, b = (i, j) if i < j else (j, i)
        r = seen.get((a, b))
        if r is None:
            ua, ub = numbers(a), numbers(b)
            ks = list(ua.keys() | ub.keys())
            p = np.array([ua.get(q, 0.0) for q in ks])
            q_ = np.array([ub.get(q, 0.0) for q in ks])
            cur, end, t = int(np.argmax(p)), int(np.argmax(q_)), 0.0
            r = []
            while cur != end and len(r) < 12:
                den = (q_ - p) - (q_[cur] - p[cur])
                with np.errstate(divide="ignore", invalid="ignore"):
                    tt = np.where(den > 1e-15, (p[cur] - p) / den, np.inf)
                tt[cur] = np.inf
                tt[tt < t - 1e-12] = np.inf
                m = int(np.argmin(tt))
                if not np.isfinite(tt[m]) or tt[m] > 1.0:
                    m, tt[m] = end, max(t, 0.5)
                t = float(min(max(tt[m], 1e-4), 1.0 - 1e-4))
                pts.append(V[a] * (1.0 - t) + V[b] * t)
                r.append((base + len(pts) - 1, ks[cur], ks[m], t))
                cur = m
            seen[(a, b)] = r
        return r if i < j else [(v, m, k, 1.0 - t) for v, k, m, t in reversed(r)]

    nT, nL, nP = [], [], []
    for f in mf.tolist():
        tri = T[f].tolist()
        ring = []
        for e in range(3):
            i, j = tri[e], tri[(e + 1) % 3]
            ring.append((i, int(top[i])))
            ring += [(v, m) for v, _, m, _ in crossings(i, j)]
        labs = [r[1] for r in ring]
        n = len(ring)
        runs = [q for q in range(n) if labs[q] != labs[q - 1]]
        if len(runs) == 2:
            for q0 in runs:
                k = labs[q0]
                poly, q = [ring[q0][0]], q0
                while labs[q % n] == k:
                    q += 1
                    poly.append(ring[q % n][0])
                for z in range(1, len(poly) - 1):
                    nT.append((poly[0], poly[z], poly[z + 1]))
                    nL.append(k)
                    nP.append(f)
        else:
            ks = sorted(set(labs))
            M = np.array([[numbers(v).get(k, 0.0) for k in ks] for v in tri])
            A = np.vstack([(M[:, 1:] - M[:, :1]).T, np.ones(3)])
            rhs = np.zeros(len(ks))
            rhs[-1] = 1.0
            w = np.clip(np.linalg.lstsq(A, rhs, rcond=None)[0], 0.02, None)
            pts.append((w / w.sum()) @ V[tri])
            c = base + len(pts) - 1
            for q in range(n):
                nT.append((ring[q][0], ring[(q + 1) % n][0], c))
                nL.append(labs[q])
                nP.append(f)
    keep = np.ones(len(T), dtype=bool)
    keep[mf] = False
    V2 = np.vstack([V, np.array(pts).reshape(-1, 3)]) if pts else V.copy()
    T2 = np.vstack([T[keep], np.array(nT, dtype=T.dtype).reshape(-1, 3)])
    lab = np.concatenate([L2[keep], np.array(nL, dtype=L.dtype)])
    par = np.concatenate([np.flatnonzero(keep), np.array(nP, dtype=np.int64)])
    return V2, T2, lab, par


def drop_specks(T, L, area, pairs, share=0.02, most=None):
    n = len(T)
    a, b = pairs[:, 0], pairs[:, 1]
    m = L[a] == L[b]
    r = np.arange(n)
    aa, bb = a[m], b[m]
    while len(aa):
        ra, rb = r[aa], r[bb]
        k = ra != rb
        if not k.any():
            break
        np.minimum.at(r, np.maximum(ra[k], rb[k]), np.minimum(ra[k], rb[k]))
        while True:
            q = r[r]
            if np.array_equal(q, r):
                break
            r = q
        aa, bb = aa[k], bb[k]
    _, c = np.unique(r, return_inverse=True)
    size = np.bincount(c, weights=area)
    lab = np.zeros(len(size), dtype=np.int64)
    lab[c] = L
    whole = np.bincount(L, weights=area)
    small = size < share * whole[lab]
    if most is not None:
        small &= size < most
    big = np.zeros(len(whole))
    np.maximum.at(big, lab, size)
    small &= size < big[lab]
    if not small.any():
        return L
    x, y = c[a], c[b]
    e = x != y
    x, y = np.concatenate([x[e], y[e]]), np.concatenate([y[e], x[e]])
    k = small[x] & ~small[y]
    if not k.any():
        return L
    key, cnt = np.unique(x[k] * np.int64(len(size)) + y[k], return_counts=True)
    o = np.lexsort((cnt, key // len(size)))
    s = (key // len(size))[o]
    last = np.r_[s[1:] != s[:-1], True]
    to = np.arange(len(size))
    to[s[last]] = (key % len(size))[o][last]
    return lab[to][c]


def smooth_line(V, T, L, progress=None, **kw):
    V = np.asarray(V, dtype=np.float64)
    T = np.asarray(T, dtype=np.int64)
    L = np.asarray(L, dtype=np.int64)
    ids, Lc = np.unique(L, return_inverse=True)
    Lc = Lc.reshape(-1).astype(np.int64)
    out = dict(V=V, T=T, L=L, parent=np.arange(len(T)), moved=0.0)
    if progress:
        progress(0.0, "Finding the bottom of every crease")
    p0, e0 = adjacency(T, len(V))
    speck = 12.0 * float(np.linalg.norm(V[e0[:, 0]] - V[e0[:, 1]], axis=1).mean()) ** 2 if len(e0) else 0.0
    clean = drop_specks(T, Lc, tri_area(V, T), p0, most=speck)
    if len(np.unique(clean)) == len(ids):
        Lc = clean
    fld = part_fields(V, T, Lc, **kw)
    if fld is None:
        return out
    if progress:
        progress(0.7, "Drawing the cut lines through the triangles")
    V2, T2, L2, par = embed(V, T, Lc, fld)
    area = tri_area(V2, T2)
    p2, _ = adjacency(T2, len(V2))
    L2 = drop_specks(T2, L2, area, p2, most=speck)
    out.update(V=V2, T=T2, L=ids[L2], parent=par, depth=fld["depth"], h=fld["h"],
               moved=float(area[L2 != Lc[par]].sum() / max(area.sum(), 1e-30)))
    return out
