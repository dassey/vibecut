import math

import numpy as np


def _dist(mask, h):
    M = np.pad(mask, 1)
    edge = np.zeros_like(M)
    edge[1:, :] |= M[1:, :] != M[:-1, :]
    edge[:-1, :] |= M[1:, :] != M[:-1, :]
    edge[:, 1:] |= M[:, 1:] != M[:, :-1]
    edge[:, :-1] |= M[:, 1:] != M[:, :-1]
    out = np.zeros(M.shape)
    for side in (True, False):
        E = np.argwhere(edge & (M != side)).astype(np.float32)
        Q = np.argwhere(M == side).astype(np.float32)
        if not len(E) or not len(Q):
            continue
        d = np.concatenate([np.sqrt(((Q[i:i + 500, None] - E[None]) ** 2).sum(2).min(1))
                            for i in range(0, len(Q), 500)])
        out[M == side] = (d - 0.5) if side else (0.5 - d)
    return out[1:-1, 1:-1] * h


def _pieces(mask):
    lab = np.where(mask, np.arange(1, mask.size + 1).reshape(mask.shape), 0)
    while True:
        new = lab.copy()
        for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
                     (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
            new[a] = np.maximum(new[a], np.where(mask[a], lab[b], 0))
        new[mask] = np.maximum(new[mask], new.ravel()[new[mask] - 1])
        if np.array_equal(new, lab):
            break
        lab = new
    ids, cnt = np.unique(lab[mask], return_counts=True)
    out = np.zeros_like(lab)
    for k, i in enumerate(ids[np.argsort(-cnt)].tolist()):
        out[lab == i] = k + 1
    return out


def outline(F, level, x0, y0, h):
    G = F - level
    G = np.where(G == 0, 1e-9, G)
    ny, nx = G.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    T = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    g = G.ravel()
    T = T[np.abs(np.sign(g[T]).sum(1)) < 3]
    nxt, at = {}, {}

    def spot(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in at:
            t = g[k[0]] / (g[k[0]] - g[k[1]])
            p, q = divmod(k[0], nx), divmod(k[1], nx)
            at[k] = (x0 + h * (p[1] + t * (q[1] - p[1])), y0 + h * (p[0] + t * (q[0] - p[0])))
        return k

    for t in T.tolist():
        s = [g[i] > 0 for i in t]
        k = [i for i in range(3) if s[i] != s[(i + 1) % 3] and s[i] != s[(i + 2) % 3]][0]
        i, j, m = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        p, q = spot(i, j), spot(i, m)
        if s[k]:
            nxt[p] = q
        else:
            nxt[q] = p
    loops = []
    while nxt:
        k0, k = next(iter(nxt.items()))
        loop = [k0]
        del nxt[k0]
        while k != k0 and k in nxt:
            loop.append(k)
            k = nxt.pop(k)
        if len(loop) > 2:
            loops.append(np.array([at[q] for q in loop]))
    return loops


def _even(loop, step):
    for _ in range(3):
        loop = 0.25 * np.roll(loop, 1, 0) + 0.5 * loop + 0.25 * np.roll(loop, -1, 0)
    d = np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    n = max(8, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n, endpoint=False)
    P = np.concatenate([loop, loop[:1]])
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def _in(P, loops):
    hit = np.zeros(len(P), dtype=int)
    for q in loops:
        r = np.roll(q, -1, 0)
        a = (q[None, :, 1] > P[:, None, 1]) != (r[None, :, 1] > P[:, None, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = q[None, :, 0] + (P[:, None, 1] - q[None, :, 1]) * (r - q)[None, :, 0] / (r - q)[None, :, 1]
        hit += (a & (P[:, None, 0] < x)).sum(1)
    return hit % 2 == 1


def slab(loops, lo, hi, step):
    from mathutils.geometry import delaunay_2d_cdt
    P = np.concatenate(loops)
    edges, at = [], 0
    for q in loops:
        n = len(q)
        edges += [(at + i, at + (i + 1) % n) for i in range(n)]
        at += n
    m = len(P)
    a, b = P.min(0), P.max(0)
    g = np.stack(np.meshgrid(np.arange(a[0], b[0], step), np.arange(a[1], b[1], step)), -1).reshape(-1, 2)
    g = g[_in(g, loops)]
    if len(g):
        far = np.concatenate([np.sqrt(((g[i:i + 500, None] - P[None]) ** 2).sum(2).min(1))
                              for i in range(0, len(g), 500)])
        g = g[far > 0.5 * step]
    v, e, f, ov, _, _ = delaunay_2d_cdt(np.concatenate([P, g]).tolist(), edges, [], 0, 1e-7)
    if len(v) != m + len(g):
        return None
    v = np.array([p[:] for p in v])
    keep = np.empty(len(v), dtype=np.int64)
    for i, o in enumerate(ov):
        keep[i] = o[0]
    f = np.array(f)
    f = f[_in(v[f].mean(1), loops)]
    v2 = np.empty_like(v)
    v2[keep] = v
    f = keep[f]
    x = v2[f]
    turn = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) < 0
    f[turn] = f[turn][:, ::-1]
    n = len(v2)

    def height(q):
        return q(v2) if callable(q) else np.full(n, float(q))

    V = np.concatenate([np.c_[v2, height(lo)], np.c_[v2, height(hi)]])
    ed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    code = ed[:, 0] * n + ed[:, 1]
    rim = ed[~np.isin(code, ed[:, 1] * n + ed[:, 0])]
    i, j = rim.T
    T = np.concatenate([f[:, ::-1], f + n, np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)])
    return V, T


class Foot:
    pass


def make(con, face, pieces, placer, o, step_max=0.35):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    mm, gap = o["mm"], o["fit_gap"]
    wall = 0.8 * mm
    on_up = placer.vol[con.up] <= placer.vol[con.dn]
    a, b = (con.up, con.dn) if on_up else (con.dn, con.up)
    A_verts = pieces[a]["verts"]
    sgn = 1.0 if on_up else -1.0
    N = con.N * sgn
    n1 = N.mean(0)
    q = con.P - con.P.mean(0)
    w, v = np.linalg.eigh(q.T @ q)
    n2 = v[:, 0] * (1.0 if v[:, 0] @ n1 > 0 else -1.0)
    X, tris = face["X"], face["tris"]
    tree = BVHTree.FromPolygons(X.tolist(), tris.tolist(), all_triangles=True)
    mine = np.zeros(len(tris), dtype=bool)
    mine[con.tri] = True
    best, why = None, "no room for a flat foot"
    for n in (n1, n2):
        if np.linalg.norm(n) < 0.3:
            continue
        n = n / np.linalg.norm(n)
        x = v[:, 2] - (v[:, 2] @ n) * n
        x /= np.linalg.norm(x)
        M = np.stack([x, np.cross(n, x), n], 1)
        c = con.P.mean(0)
        Q = (con.P - c) @ M
        low = float(((A_verts - c) @ n).max())
        zp = low + 0.25 * mm
        wide = min(np.ptp(Q[:, 0]), np.ptp(Q[:, 1]))
        if zp - float(np.median(Q[:, 2])) > min(max(3.0 * mm, 0.6 * wide), 8.0 * mm):
            why = "the piece reaches too far past its cut"
            continue
        lo, hi = Q[:, :2].min(0), Q[:, :2].max(0)
        h = max(min(step_max * mm, float((hi - lo).min()) / 24.0), math.sqrt(float(np.prod(hi - lo + mm)) / 9000.0))
        xs, ys = np.arange(lo[0] - 3 * h, hi[0] + 3 * h, h), np.arange(lo[1] - 3 * h, hi[1] + 3 * h, h)
        gx, gy = np.meshgrid(xs, ys)
        S = np.stack([gx.ravel(), gy.ravel()], 1)
        top = float(Q[:, 2].min()) - 5 * mm
        O = c + S @ M[:, :2].T + top * n
        H = np.full(len(S), np.nan)
        d = Vector(n)
        far = zp - top + 5 * mm
        for i, p in enumerate(O.tolist()):
            p = Vector(p)
            hit = tree.ray_cast(p, d, far)
            if hit[0] is None or not mine[hit[2]]:
                continue
            again = tree.ray_cast(hit[0] + d * (0.05 * mm), d, far)
            if again[0] is None:
                H[i] = top + hit[3]
        ok = ~np.isnan(H)
        if ok.sum() < 20:
            continue
        I = np.flatnonzero(ok)
        deep = np.ceil((zp + 0.6 * mm - H[I]) / (0.8 * mm)).astype(int) + 1
        for k in range(int(deep.max())):
            m = deep > k
            z = np.minimum(H[I[m]] + 0.8 * mm * k, zp + 0.6 * mm)
            P = c + S[I[m]] @ M[:, :2].T + z[:, None] * n
            ok[I[m]] &= placer.inside(b, con.face, P, wall)
        P = c + S[I] @ M[:, :2].T + (H[I] - 0.7 * mm)[:, None] * n
        ok[I] &= placer.inside(a, con.face, P, 0.15 * mm)
        mask = ok.reshape(gx.shape)
        r = 1.0 * mm
        core = _pieces(_dist(mask, h) > r)
        if not (core == 1).any():
            continue
        D = _dist(core == 1, h) + r
        for _ in range(2):
            E = np.pad(D, 1, mode="edge")
            D = (E[1:-1, 1:-1] * 4 + E[:-2, 1:-1] + E[2:, 1:-1] + E[1:-1, :-2] + E[1:-1, 2:]) / 8.0
        area = float((D > 0).sum()) * h * h
        if best is not None and area <= best.area:
            continue
        Hg = H.reshape(gx.shape)
        fill = np.where(np.isnan(Hg), 0.0, Hg)
        wgt = (~np.isnan(Hg)).astype(float)
        for _ in range(8):
            def blur(Z):
                E = np.pad(Z, 1)
                return E[:-2, 1:-1] + E[2:, 1:-1] + E[1:-1, :-2] + E[1:-1, 2:]
            u, t = blur(fill * wgt), blur(wgt)
            new = (wgt == 0) & (t > 0)
            fill[new], wgt[new] = (u / np.maximum(t, 1e-9))[new], 1.0

        def skin(up, fill=fill, x0=xs[0], y0=ys[0], h=h):
            def f(p):
                i = np.clip((p[:, 0] - x0) / h, 0, fill.shape[1] - 1.001)
                j = np.clip((p[:, 1] - y0) / h, 0, fill.shape[0] - 1.001)
                i0, j0 = i.astype(int), j.astype(int)
                u, t = i - i0, j - j0
                return ((fill[j0, i0] * (1 - u) + fill[j0, i0 + 1] * u) * (1 - t)
                        + (fill[j0 + 1, i0] * (1 - u) + fill[j0 + 1, i0 + 1] * u) * t) - up
            return f

        f = Foot()
        f.area, f.share, f.M, f.c, f.z, f.a, f.b = area, area / con.area, M, c, zp, a, b
        got = (D > 0) & ~np.isnan(Hg)
        rim = zp - Hg[got & (D < 2.5 * h)]
        f.step = zp - float(np.percentile(Hg[got], 1))
        f.hold = float(np.percentile(rim, 20)) if len(rim) else 0.0
        f.high = float(np.percentile(zp - Hg[got], 99.0))
        f.D, f.grid = D, (xs, ys, h)
        f.skin = skin
        best = f
    if best is None:
        return None, why
    f = best
    xs, ys, h = f.grid
    if f.high < 0.45 * mm:
        return None, "flat already"
    if f.area < 10.0 * mm * mm or float(f.D.max()) < 1.5 * mm or f.share < 0.2:
        return None, "no room for a flat foot"
    line = max(h, 0.3 * mm)

    def loops(level):
        return [_even(q, line) for q in outline(f.D, level, xs[0], ys[0], h) if len(q) > 6]

    f.loops = loops(0.0)
    toe = 0.35 * mm
    main = slab(f.loops, f.skin(0.7 * mm), f.z - toe, 1.2 * mm)
    tip = slab(loops(toe), f.z - 2 * toe, f.z, 2.0 * mm)
    hole = slab(loops(-gap), f.skin(0.9 * mm + gap), f.z + gap, 1.2 * mm)
    if main is None or tip is None or hole is None:
        return None, "no room for a flat foot"
    k = max(1, int(round(0.5 * mm / h)))
    j, i = (q[::1] for q in np.nonzero(f.D[::k, ::k] > 0.5 * h))
    f.end = np.c_[xs[i * k], ys[j * k], f.D[::k, ::k][j, i] - toe]
    k = max(1, int(round(mm / h)))
    j, i = np.nonzero(f.D[::k, ::k] > -h)
    x, y = xs[i * k], ys[j * k]
    lo = f.skin(0.0)(np.c_[x, y])
    f.fill = np.concatenate([np.c_[x, y, np.minimum(lo + t * mm, f.z)][lo + (t - 1) * mm < f.z]
                             for t in range(int(math.ceil((f.z - lo.min()) / mm)) + 1)]) @ f.M.T + f.c
    f.skin = f.D = None
    f.add = [("+",) + main, ("+",) + tip]
    f.cut = [("+",) + hole]
    return f, ""
