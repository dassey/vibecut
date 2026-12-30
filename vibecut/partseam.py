import hashlib
import importlib
import importlib.util
import math
import threading
import os
import sys

import numpy as np

try:
    import openvdb as _vdb
except Exception:
    _vdb = None


def _sibling(name):
    if __package__:
        return importlib.import_module("." + name, __package__)
    m = sys.modules.get("vc_" + name)
    if m is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
        sp = importlib.util.spec_from_file_location("vc_" + name, p)
        m = importlib.util.module_from_spec(sp)
        sys.modules["vc_" + name] = m
        sp.loader.exec_module(m)
    return m


RELAY = None


class Stopped(Exception):
    pass


def _main_thread(fn):
    def call(*args, **kw):
        relay = RELAY
        if relay is None or threading.get_ident() != relay.ident:
            return fn(*args, **kw)
        return relay.ask(lambda: fn(*args, **kw))
    call.__doc__ = fn.__doc__
    return call


def available():
    return _vdb is not None


DEFAULTS = dict(
    mm=1.0,
    fit_gap=0.0,
    plate=1.2,
    grid=384,
    max_cells=90e6,
    min_area=1.5,
    crumb=0.02,
    need=0.985,
    soft=0.90,
    tries=6,
    more=8,
    least=0.0,
)


def _components(n, a, b):
    p = np.arange(n)
    while True:
        pa, pb = p[a], p[b]
        m = pa != pb
        if not m.any():
            return p
        np.minimum.at(p, np.maximum(pa[m], pb[m]), np.minimum(pa[m], pb[m]))
        while True:
            q = p[p]
            if np.array_equal(q, p):
                break
            p = q


def signed_volume(verts, tris):
    if not len(tris):
        return 0.0
    o = verts[tris[0, 0]]
    a, b, c = verts[tris[:, 0]] - o, verts[tris[:, 1]] - o, verts[tris[:, 2]] - o
    return float((a * np.cross(b, c)).sum() / 6.0)


def open_edges(T, nv):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = e.min(1) * np.int64(nv + 1) + e.max(1)
    return int((np.unique(key, return_counts=True)[1] != 2).sum())


def weld(V, T):
    size = float((V.max(0) - V.min(0)).max()) or 1.0
    q = np.rint((V - V.min(0)) / (size * 1e-7)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if len(first) == len(V):
        return V, T, np.arange(len(T))
    T2 = inv[T]
    keep = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    return V[first], T2[keep], np.flatnonzero(keep)


def close_holes(V, T, L):
    nv = len(V)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    owner = np.tile(np.arange(len(T)), 3)
    key = e.min(1) * np.int64(nv + 1) + e.max(1)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    rim = cnt[inv.reshape(-1)] == 1
    if not rim.any():
        return V, T, L, 0, 0
    nxt = {}
    for (a, b), t in zip(e[rim].tolist(), owner[rim].tolist()):
        nxt.setdefault(a, []).append((b, t))
    new_v, new_t, new_l, loops = [], [], [], 0
    while nxt:
        start = next(iter(nxt))
        a, loop = start, []
        while a in nxt:
            b, t = nxt[a].pop()
            if not nxt[a]:
                del nxt[a]
            loop.append((a, b, t))
            a = b
            if a == start:
                break
        if a != start or len(loop) < 3:
            continue
        mid = nv + len(new_v)
        new_v.append(V[[x[0] for x in loop]].mean(0))
        for a, b, t in loop:
            new_t.append((b, a, mid))
            new_l.append(L[t])
        loops += 1
    if not loops:
        return V, T, L, 0, int(rim.sum())
    return (np.vstack([V, np.array(new_v)]), np.vstack([T, np.array(new_t, dtype=T.dtype)]),
            np.concatenate([L, np.array(new_l, dtype=L.dtype)]), loops, int(rim.sum()))


def fins(T, nv):
    keep = np.arange(len(T))
    for _ in range(60):
        t = T[keep]
        a, b = t.ravel(), t[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b) * np.int64(nv + 1) + np.maximum(a, b)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        n = cnt[inv.reshape(-1)].reshape(-1, 3)
        bad = (n == 1).any(1) & (n > 2).any(1)
        if not bad.any():
            break
        keep = keep[~bad]
    return keep


def once(T):
    lo, hi = T.min(1), T.max(1)
    mid = T.sum(1) - lo - hi
    turn = ((T[:, 0] == lo) & (T[:, 1] == mid)) | ((T[:, 1] == lo) & (T[:, 2] == mid)) \
        | ((T[:, 2] == lo) & (T[:, 0] == mid))
    o = np.lexsort((np.arange(len(T)), hi, mid, lo))
    new = np.r_[True, (lo[o][1:] != lo[o][:-1]) | (mid[o][1:] != mid[o][:-1]) | (hi[o][1:] != hi[o][:-1])]
    if new.all():
        return np.arange(len(T))
    grp = np.cumsum(new) - 1
    way = np.where(turn[o], 1, -1)
    net = np.bincount(grp, weights=way).astype(int)
    ok = np.flatnonzero(way == np.sign(net)[grp])
    _, first = np.unique(grp[ok], return_index=True)
    return np.sort(o[ok[first]])


def unpinch(V, T):
    n = len(T)
    a = np.concatenate([T[:, 0], T[:, 1], T[:, 2]])
    b = np.concatenate([T[:, 1], T[:, 2], T[:, 0]])
    ca = np.concatenate([np.arange(n) * 3, np.arange(n) * 3 + 1, np.arange(n) * 3 + 2])
    cb = np.concatenate([np.arange(n) * 3 + 1, np.arange(n) * 3 + 2, np.arange(n) * 3])
    fwd = a < b
    key = np.minimum(a, b) * np.int64(len(V)) + np.maximum(a, b)
    f, g = np.flatnonzero(fwd), np.flatnonzero(~fwd)
    f, g = f[np.argsort(key[f], kind="stable")], g[np.argsort(key[g], kind="stable")]
    bad = 0
    if len(f) != len(g) or not np.array_equal(key[f], key[g]):
        def turn(k):
            first = np.r_[True, k[1:] != k[:-1]]
            at = np.flatnonzero(first)
            return np.arange(len(k)) - at[np.cumsum(first) - 1]
        kf, kg = key[f] * 64 + np.minimum(turn(key[f]), 63), key[g] * 64 + np.minimum(turn(key[g]), 63)
        _, i, j = np.intersect1d(kf, kg, return_indices=True)
        bad = len(f) + len(g) - len(i) - len(j)
        f, g = f[i], g[j]
    c = _components(3 * n, np.concatenate([ca[f], cb[f]]), np.concatenate([cb[g], ca[g]]))
    used, inv = np.unique(c, return_inverse=True)
    return V[T.ravel()[used]], inv.reshape(-1, 3).astype(np.int64), bad


def undouble(V, T, src):
    for _ in range(12):
        a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
        n = np.int64(len(V))
        key = np.minimum(a, b) * n + np.maximum(a, b)
        o = np.argsort(key, kind="stable")
        ks = key[o]
        at = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        cnt = np.diff(np.r_[at, len(ks)])
        many = np.flatnonzero((cnt > 2) & (cnt % 2 == 0))
        if not len(many):
            break
        busy, new, drop, add_t, add_s = set(), [], [], [], []
        for g in many.tolist():
            c = o[at[g]:at[g] + cnt[g]].tolist()
            one = [x for x in c if a[x] < b[x]]
            two = [x for x in c if a[x] > b[x]]
            if not one or not two:
                continue
            x, y = one[0], two[0]
            if x // 3 in busy or y // 3 in busy or x // 3 == y // 3:
                continue
            busy.update((x // 3, y // 3))
            m = len(V) + len(new)
            new.append((V[a[x]] + V[b[x]]) * 0.5)
            for e in (x, y):
                f, k = e // 3, e % 3
                p, q, r = int(T[f, k]), int(T[f, (k + 1) % 3]), int(T[f, (k + 2) % 3])
                drop.append(f)
                add_t += [(p, m, r), (m, q, r)]
                add_s += [src[f]] * 2
        if not new:
            break
        keep = np.ones(len(T), dtype=bool)
        keep[drop] = False
        V = np.vstack([V, np.array(new)])
        T = np.vstack([T[keep], np.array(add_t, dtype=T.dtype)])
        src = np.r_[src[keep], np.array(add_s, dtype=src.dtype)]
    return V, T, src


@_main_thread
def same_way(V, T):
    import bmesh
    import bpy
    me = bpy.data.meshes.new("vc_turn")
    me.from_pydata(V.tolist(), [], T.tolist())
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        if len(me.polygons) != len(T):
            return T
        out = np.empty(3 * len(T), dtype=np.int32)
        me.loops.foreach_get("vertex_index", out)
        return out.reshape(-1, 3).astype(np.int64)
    finally:
        bm.free()
        bpy.data.meshes.remove(me)


class Depth:

    def __init__(self, V, T, grid, max_cells, reach):
        size = float((V.max(0) - V.min(0)).max())
        h = size / float(grid)
        ext = (V.max(0) - V.min(0)) / h + 26
        while float(np.prod(ext)) > max_cells:
            h *= 1.1
            ext = (V.max(0) - V.min(0)) / h + 26
        self.h = h
        band = int(np.clip(np.ceil(reach / h), 4, 12))
        self.levels = [self._grid(V, T, h, band), self._grid(V, T, size / 90.0, 14)]

    @staticmethod
    def _grid(V, T, h, band):
        lo = V.min(0) - (4 + band) * h
        dims = np.ceil((V.max(0) - lo) / h).astype(int) + 5 + band
        g = _vdb.FloatGrid.createLevelSetFromPolygons(
            np.ascontiguousarray((V - lo) / h, dtype=np.float32),
            triangles=np.ascontiguousarray(T, dtype=np.uint32),
            transform=_vdb.createLinearTransform(voxelSize=1.0), halfWidth=float(band))
        phi = np.empty(tuple(int(x) for x in dims), dtype=np.float32)
        g.copyToArray(phi, ijk=(0, 0, 0))
        return phi, lo, h, band

    @staticmethod
    def _read(level, X):
        phi, lo, h, band = level
        q = (X - lo) / h
        q = np.clip(q, 0.001, np.array(phi.shape) - 1.001)
        i = np.floor(q).astype(np.int64)
        f = q - i
        ny, nz = phi.shape[1], phi.shape[2]
        base = (i[:, 0] * ny + i[:, 1]) * nz + i[:, 2]
        flat = phi.ravel()
        c = np.empty((2, 2, 2, len(X)))
        for a in (0, 1):
            for b in (0, 1):
                for d in (0, 1):
                    c[a, b, d] = flat[base + (a * ny + b) * nz + d]
        x, y, z = f.T
        cx = c[0] * (1 - x) + c[1] * x
        cxy = cx[0] * (1 - y) + cx[1] * y
        val = cxy[0] * (1 - z) + cxy[1] * z
        gz = cxy[1] - cxy[0]
        cz = cx[1] - cx[0]
        gy = cz[0] * (1 - z) + cz[1] * z
        dx = c[1] - c[0]
        dxy = dx[0] * (1 - y) + dx[1] * y
        gx = dxy[0] * (1 - z) + dxy[1] * z
        return val * h, np.stack([gx, gy, gz], 1)

    def model(self, X):
        d, g = self._read(self.levels[0], X)
        lim = (self.levels[0][3] - 1.0) * self.h
        far = np.abs(d) >= lim
        if far.any():
            d2, g2 = self._read(self.levels[1], X[far])
            ok = np.sign(d2) == np.sign(d[far])
            at = np.flatnonzero(far)[ok]
            d[at] = np.sign(d2[ok]) * np.maximum(np.abs(d2[ok]), lim)
            g[at] = g2[ok]
        return d, g

    def solid(self, X, caps, reach):
        d, g = self.model(X)
        if caps:
            r = np.full(len(X), reach)
            sg = np.zeros(len(X))
            way = np.zeros_like(X)
            for wall, side in caps:
                wall.nearer(X, side, r, sg, way)
            m = (sg != 0) & (sg * r > d)
            d[m] = (sg * r)[m]
            g[m] = way[m]
        return d, g


class Wall:

    def __init__(self, X, tris, nxt):
        from mathutils.bvhtree import BVHTree
        self.X, self.tris, self.m, self.nxt = X, tris, len(nxt), nxt
        self.tree = BVHTree.FromPolygons(X.tolist(), tris.tolist(), all_triangles=True)
        self.lo, self.hi = X.min(0), X.max(0)
        n = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        self.vn = _vert_normals(X, tris, len(X))

    def fold_tris(self, near):
        hit = np.array(self.tree.overlap(self.tree)).reshape(-1, 2)
        hit = hit[hit[:, 0] < hit[:, 1]]
        if len(hit):
            a, b = self.tris[hit[:, 0]], self.tris[hit[:, 1]]
            hit = np.unique(hit[~(a[:, :, None] == b[:, None]).any((1, 2))])
        if len(hit):
            hit = hit[_nearest(self.X[:self.m], self.X[self.tris[hit]].mean(1)) > near]
        return hit

    def side_of(self, P):
        r, sg = np.full(len(P), 1e30), np.zeros(len(P))
        self.nearer(P, 1.0, r, sg, np.zeros_like(P))
        return -1.0 if float(sg.sum()) > 0 else 1.0

    def crosses(self, other):
        if (self.lo > other.hi).any() or (other.lo > self.hi).any():
            return False
        hit = self.tree.overlap(other.tree)
        if not hit:
            return False
        i, j = np.array(hit).T
        a, b = self.X[self.tris[i]], other.X[other.tris[j]]
        same = (np.abs(a[:, :, None] - b[:, None]).max(3) < 1e-9).any((1, 2))
        return bool((~same).any())

    def nearer(self, X, side, r, sg, way):
        from mathutils import Vector
        far = float(r.max())
        near = np.flatnonzero(((X > self.lo - far) & (X < self.hi + far)).all(1))
        if not len(near):
            return
        find = self.tree.find_nearest
        hit, P, F, R = [], [], [], []
        for i, x, lim in zip(near.tolist(), X[near].tolist(), r[near].tolist()):
            p, _, f, q = find(Vector(x), lim)
            if p is not None and q < lim:
                hit.append(i)
                P.append(p[:])
                F.append(f)
                R.append(q)
        if not hit:
            return
        hit, P, F, R = np.array(hit), np.array(P), np.array(F), np.array(R)
        t = self.tris[F]
        A, B, C = self.X[t[:, 0]], self.X[t[:, 1]], self.X[t[:, 2]]
        n = np.cross(B - A, C - A)
        nn = np.maximum((n * n).sum(1), 1e-30)
        w = np.stack([(np.cross(C - B, P - B) * n).sum(1) / nn, (np.cross(A - C, P - C) * n).sum(1) / nn,
                      (np.cross(B - A, P - A) * n).sum(1) / nn], 1)
        rim = np.zeros(len(P), dtype=bool)
        at = t < self.m
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            x, y = np.minimum(t[:, i], self.m - 1), np.minimum(t[:, j], self.m - 1)
            edge = at[:, i] & at[:, j] & ((self.nxt[x] == y) | (self.nxt[y] == x))
            rim |= edge & (w[:, k] < 1e-4)
            rim |= at[:, k] & (w[:, k] > 1.0 - 1e-4)
        v = X[hit] - P
        N = (np.clip(w, 0, 1)[:, :, None] * self.vn[t]).sum(1) * side
        s = np.where((v * N).sum(1) > 0, 1.0, -1.0)
        ok = ~rim
        hit, v, R, s, N = hit[ok], v[ok], R[ok], s[ok], N[ok]
        r[hit] = R
        sg[hit] = s
        way[hit] = np.where((R > 1e-6)[:, None], v / np.maximum(R, 1e-6)[:, None] * s[:, None], N)


def _vert_normals(X, tris, n):
    fn = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    N = np.zeros((n, 3))
    for k in range(3):
        a = X[tris[:, (k + 1) % 3]] - X[tris[:, k]]
        b = X[tris[:, (k + 2) % 3]] - X[tris[:, k]]
        w = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
        u = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None] * w[:, None]
        for j in range(3):
            N[:, j] += np.bincount(tris[:, k], weights=u[:, j], minlength=n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]


def _plane(P):
    Q = np.roll(P, -1, 0)
    seg = np.linalg.norm(Q - P, axis=1)
    c = ((P + Q) * 0.5 * seg[:, None]).sum(0) / max(seg.sum(), 1e-30)
    av = 0.5 * np.cross(P - c, Q - c).sum(0)
    area = float(np.linalg.norm(av))
    n = av / max(area, 1e-30)
    off = float(np.sqrt((((P - c) @ n) ** 2 * seg).sum() / max(seg.sum(), 1e-30)))
    rad = float((np.linalg.norm(P - c, axis=1) * seg).sum() / max(seg.sum(), 1e-30))
    return c, n, off, rad, area, float(seg.sum())


def _nearest(P, X):
    from mathutils.kdtree import KDTree
    t = KDTree(len(P))
    for i, p in enumerate(P.tolist()):
        t.insert(p, i)
    t.balance()
    return np.array([t.find(x)[2] for x in X.tolist()])


def _ring(loops):
    out, at = [], 0
    for P in loops:
        out.append(at + np.roll(np.arange(len(P)), -1))
        at += len(P)
    return np.concatenate(out)


def _graded(Q, h0, grow, top):
    lo, hi = Q.min(0), Q.max(0)
    Q3 = np.c_[Q, np.zeros(len(Q))]
    out = []
    s = h0
    while True:
        last = 2.0 * s > top
        nx, ny = int((hi[0] - lo[0]) / s) + 2, int((hi[1] - lo[1]) / (s * 0.866)) + 2
        far = (2.0 * s - h0) / grow
        if nx * ny > 400000:
            k = int(math.ceil(far / s)) + 1
            ij = np.stack([np.rint((Q[:, 0] - lo[0]) / s), np.rint((Q[:, 1] - lo[1]) / (s * 0.866))], 1)
            r = np.arange(-k, k + 1)
            o = np.stack(np.meshgrid(r, r), -1).reshape(-1, 2)
            ij = np.unique((ij[:, None] + o[None]).reshape(-1, 2), axis=0)
        else:
            ij = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1).reshape(-1, 2)
        p = np.stack([lo[0] + (ij[:, 0] + 0.5 * (ij[:, 1] % 2)) * s, lo[1] + ij[:, 1] * s * 0.866], 1)
        p = p[((p > lo) & (p < hi)).all(1)]
        if len(p):
            d = _nearest(Q3, np.c_[p, np.zeros(len(p))])
            want = h0 + grow * d
            m = (d > 0.7 * s) & (want >= s) & (last | (want < 2.0 * s))
            out.append(p[m])
        if last:
            break
        s *= 2.0
    return np.concatenate(out) if out else np.zeros((0, 2))


def _turned(tris, a, b):
    x, y = tris.ravel(), tris[:, [1, 2, 0]].ravel()
    if ((x == a) & (y == b)).any():
        return True
    if ((x == b) & (y == a)).any():
        return False
    return None


def _fits(tris, nxt):
    a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()
    n = np.int64(tris.max()) + 1
    key, cnt = np.unique(a * n + b, return_counts=True)
    if (cnt > 1).any():
        return False
    one = key[~np.isin(key, np.unique(b * n + a))]
    i = np.arange(len(nxt))
    return np.array_equal(one, np.sort(i * n + nxt)) or np.array_equal(one, np.sort(nxt * n + i))


def _fill(ps, rims, scale, h0, top, place):
    Q = np.concatenate(rims)
    m = len(Q)
    extra = _graded(Q, h0, 0.45, top)
    try:
        pts, tris, src = ps._cdt(rims, scale, extra if len(extra) else None)
    except Exception:
        return None
    if not len(tris) or any(s is None for s in src):
        return None
    at = np.cumsum([0] + [len(q) for q in rims])
    to = np.array([m + s[1] if s[0] == "S" else at[s[0]] + s[1] for s in src])
    t = to[tris]
    used = np.unique(t[t >= m])
    back = np.arange(m + len(extra))
    back[used] = m + np.arange(len(used))
    t = back[t]
    if len(np.unique(t[t < m])) != m:
        return None
    return place(extra[used - m]), t


def _flat_start(loops, c, n, h0, top):
    ps = _sibling("partsplit")
    e1, e2 = ps._frame(n)
    rims = [np.stack([(P - c) @ e1, (P - c) @ e2], 1) for P in loops]
    scale = float(max(np.abs(q).max() for q in rims)) or 1.0
    r = _fill(ps, rims, scale, h0, top, lambda q: c + q[:, :1] * e1 + q[:, 1:] * e2)
    if r is None or not _fits(r[1], _ring(loops)):
        return None
    return np.concatenate(loops + [r[0]]), r[1]


def _round_start(P):
    ps = _sibling("partsplit")
    store = ps.VertStore(P)
    t = ps.membrane_cap(store, np.arange(len(P)))
    if t is None or not _fits(np.asarray(t), _ring([P])):
        return None
    return store.array(), np.asarray(t, dtype=np.int64)


def _small_start(P, h0, top, depth, caps, thick, most=150):
    m = len(P)
    if m < 4:
        return None
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    run = np.r_[0.0, np.cumsum(seg)]
    n = min(m, most)
    pick = np.unique(np.searchsorted(run[:-1], np.arange(n) * run[-1] / n).clip(0, m - 1))
    n = len(pick)
    if n < 4:
        return None
    Q = P[pick]
    W = np.zeros((n, n))
    K = np.full((n, n), -1)
    for ln in range(2, n):
        i = np.arange(n - ln)
        j = i + ln
        k = i[:, None] + np.arange(1, ln)[None]
        A, B, C = Q[i][:, None], Q[k], Q[j][:, None]
        area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=2)
        d, _ = depth.model(((A + B + C) / 3.0).reshape(-1, 3))
        area = area * (1.0 + 10.0 * np.clip(1.0 + d / thick, 0.0, 1.0).reshape(area.shape) ** 2)
        cost = W[i[:, None], k] + W[k, j[:, None]] + area
        b = cost.argmin(1)
        W[i, j] = cost[i, b]
        K[i, j] = k[i, b]
    tris, todo = [], [(0, n - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        k = int(K[i, j])
        tris.append((i, k, j))
        todo += [(i, k), (k, j)]
    return _refine(P, pick, tris, h0, top)


def _inner_edges(T, n):
    a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * np.int64(n) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    s = np.flatnonzero(key[o][1:] == key[o][:-1])
    return o[s], o[s + 1]


def _apart(score, x, y, nf):
    top = np.full(nf, -np.inf)
    np.maximum.at(top, x // 3, score)
    np.maximum.at(top, y // 3, score)
    return np.flatnonzero((score >= top[x // 3]) & (score >= top[y // 3]))


def _corners(T, x):
    f, k = x // 3, x % 3
    return T[f, k], T[f, (k + 1) % 3], T[f, (k + 2) % 3]


def _refine(P, pick, tris, h0, top):
    m, n = len(P), len(pick)
    ends = np.r_[pick, pick[0] + m]
    pts, T = [], []
    for i, k, j in tris:
        ring = []
        for a, b in ((i, k), (k, j), (j, i)):
            ring.append(int(pick[a]))
            if (b - a) % n == 1:
                ring += [q % m for q in range(int(ends[a]) + 1, int(ends[a + 1]))]
        if len(ring) == 3:
            T.append(ring)
        else:
            c = m + len(pts)
            pts.append(P[[pick[i], pick[k], pick[j]]].mean(0))
            T += [(ring[q], ring[(q + 1) % len(ring)], c) for q in range(len(ring))]
    T = np.array(T, dtype=np.int64)
    X = np.concatenate([P, np.array(pts).reshape(-1, 3)])
    far = np.zeros(len(X))
    if len(X) > m:
        far[m:] = _nearest(P, X[m:])
    jig = np.random.default_rng(5)
    for step in range(60):
        x, y = _inner_edges(T, len(X))
        a, b, c = _corners(T, x)
        d = _corners(T, y)[2]
        ln = np.linalg.norm(X[a] - X[b], axis=1)
        mid = 0.5 * (far[a] + far[b])
        over = ln / np.minimum(1.2 * h0 + 0.9 * mid, top)
        across = (mid == 0.0) & (over > 1.6)
        if across.any():
            over[across] = ln[across] / np.minimum(
                1.2 * h0 + 0.9 * _nearest(P, 0.5 * (X[a[across]] + X[b[across]])), top)
        big = np.flatnonzero(over > 1.6)
        if len(big) and len(X) < 7 * m + 6000:
            s = big[_apart(ln[big] + 1e-9 * jig.random(len(big)), x[big], y[big], len(T))]
            v = np.arange(len(X), len(X) + len(s))
            new = 0.5 * (X[a[s]] + X[b[s]])
            keep = np.ones(len(T), dtype=bool)
            keep[x[s] // 3] = keep[y[s] // 3] = False
            T = np.concatenate([T[keep], np.stack([a[s], v, c[s]], 1), np.stack([v, b[s], c[s]], 1),
                                np.stack([b[s], v, d[s]], 1), np.stack([v, a[s], d[s]], 1)])
            X = np.concatenate([X, new])
            far = np.r_[far, _nearest(P, new)]
        for _ in range(4):
            x, y = _inner_edges(T, len(X))
            a, b, c = _corners(T, x)
            d = _corners(T, y)[2]

            def angle(p, q, r):
                u, w = X[q] - X[p], X[r] - X[p]
                return np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), (u * w).sum(1))
            bad = angle(c, a, b) + angle(d, a, b) - math.pi
            size = np.int64(len(X))
            have = np.unique(np.minimum(T, T[:, [1, 2, 0]]) * size + np.maximum(T, T[:, [1, 2, 0]]))
            ok = (bad > 1e-3) & (c != d) & ~np.isin(np.minimum(c, d) * size + np.maximum(c, d), have)
            n0 = np.cross(X[b] - X[a], X[c] - X[a]) + np.cross(X[a] - X[b], X[d] - X[b])
            ok &= (np.cross(X[d] - X[c], X[a] - X[c]) * -n0).sum(1) < 0
            ok &= (np.cross(X[c] - X[d], X[b] - X[d]) * -n0).sum(1) < 0
            q = np.flatnonzero(ok)
            if not len(q):
                break
            q = q[_apart(bad[q] + 1e-9 * jig.random(len(q)), x[q], y[q], len(T))]
            e = np.minimum(c[q], d[q]) * size + np.maximum(c[q], d[q])
            q = q[np.unique(e, return_index=True)[1]]
            T[x[q] // 3] = np.stack([a[q], d[q], c[q]], 1)
            T[y[q] // 3] = np.stack([d[q], b[q], c[q]], 1)
        i, j = T.ravel(), T[:, [1, 2, 0]].ravel()
        deg = np.maximum(np.bincount(np.r_[i, j], minlength=len(X)), 1)[:, None]
        Y = np.stack([np.bincount(np.r_[i, j], weights=X[np.r_[j, i], k], minlength=len(X))
                      for k in range(3)], 1) / deg
        X[m:] += 0.4 * (Y[m:] - X[m:])
        if not len(big):
            break
    if not _fits(T, _ring([P])):
        return None
    return X, T


def _band_start(A, B):
    ps = _sibling("partsplit")
    B = B[::-1]

    def spread(P):
        seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        t = np.r_[0.0, np.cumsum(seg)]
        return t / t[-1], np.concatenate([P, P[:1]]), t[-1], float(np.median(seg))

    def at(t, P, u):
        u = np.mod(u, 1.0)
        return np.stack([np.interp(u, t, P[:, k]) for k in range(3)], 1)

    (ta, Pa, la, ha), (tb, Pb, lb, hb) = spread(A), spread(B)
    u = np.arange(180) / 180.0
    a, b = at(ta, Pa, u), at(tb, Pb, u)
    off = [float(np.linalg.norm(a - np.roll(b, -k, 0), axis=1).mean()) for k in range(180)]
    k = int(np.argmin(off))
    wide = off[k]
    q = float(np.clip(math.pi * wide / max(0.5 * (la + lb), 1e-30), 0.02, 0.8))
    rho = (1.0 - q) / (1.0 + q)
    pa = 2.0 * math.pi * ta[:-1]
    pb = 2.0 * math.pi * (tb[:-1] - k / 180.0)
    rims = [np.stack([np.cos(pa), np.sin(pa)], 1), rho * np.stack([np.cos(pb), np.sin(pb)], 1)]
    unit = 2.0 * math.pi / la

    def place(p):
        r = np.linalg.norm(p, axis=1)
        w = np.clip((1.0 - r) / (1.0 - rho), 0.0, 1.0)[:, None]
        v = np.arctan2(p[:, 1], p[:, 0]) / (2.0 * math.pi)
        return at(ta, Pa, v) * (1.0 - w) + at(tb, Pb, v + k / 180.0) * w

    r = _fill(ps, rims, 1.0, max(min(ha, hb) * unit, 1.5e-3), 0.25 * (1.0 - rho) + 1e-3, place)
    if r is None:
        return None
    X, t = r
    m, nb = len(A), len(B)
    t = np.where((t >= m) & (t < m + nb), m + (nb - 1 - (t - m)), t)
    loops = [A, B[::-1]]
    if not _fits(t, _ring(loops)):
        return None
    return np.concatenate(loops + [X]), t


def _tighten(X, tris, m, rounds):
    pl = _sibling("partline")
    n = len(X)
    if n == m:
        return X
    free = np.arange(n) >= m
    for _ in range(rounds):
        A = pl.Rows(*pl.cot_edges(X, tris), n)
        dg = np.where(free, A.diag, 1.0)
        U = np.where(free[:, None], 0.0, X)

        def mul(x):
            y = x * free[:, None]
            return np.where(free[:, None], dg[:, None] * y - A.off(y), x)

        rhs = np.where(free[:, None], A.off(U), X)
        Y = pl.pcg(mul, dg, rhs, X, tol=1e-5, most=400)
        step = float(np.abs(Y - X).max())
        X = Y
        if step < 1e-3 * float(np.ptp(X[:m], axis=0).max()):
            break
    return X


class Face:

    def __init__(self, X, tris, nxt, inside, bowl, near):
        self.X, self.tris, self.nxt, self.inside, self.bowl = X, tris, nxt, inside, bowl
        self.m = len(nxt)
        self.trim = False
        self.wall = Wall(X, tris, nxt)
        self.folds = len(self.wall.fold_tris(near)) > 2


def _samples(X, tris):
    a = 0.5 * np.linalg.norm(np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]]), axis=1)
    A, B, C = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    P = np.concatenate([(A + B + C) / 3.0, (A + B) * 0.5, (B + C) * 0.5, (C + A) * 0.5])
    return P, np.tile(a, 4) * 0.25


def make_face(loops, depth, caps, o):
    mm = o["mm"]
    P = np.concatenate(loops)
    nxt = _ring(loops)
    m = len(P)
    longest = max(loops, key=lambda q: float(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum()))
    c, n, off, rad, area, per = _plane(longest)
    seg = np.linalg.norm(P[nxt] - P, axis=1)
    h0 = max(float(np.median(seg)), per / 4000.0)
    top = max(1.5 * mm, rad / 10.0)
    ways = []
    if len(loops) == 1:
        if off < 0.5 * rad:
            ways.append(lambda: _flat_start(loops, c, n, h0, top))
        ways.append(lambda: _round_start(P))
        ways.append(lambda: _small_start(P, h0, top, depth, caps, min(o["plate"], 0.3 * rad)))
    else:
        if float(np.abs((P - c) @ n).max()) < 0.3 * rad:
            ways.append(lambda: _flat_start(loops, c, n, h0, top))
        if len(loops) == 2:
            ways.append(lambda: _band_start(*loops))
    best = None
    for way in ways:
        start = way()
        if start is None:
            continue
        f = _settle(P, nxt, start, h0, depth, caps, o)
        if best is None or (f.folds, -f.inside) < (best.folds, -best.inside):
            best = f
        if not f.folds and f.inside >= o["need"]:
            break
    return best


def _settle(P, nxt, start, h0, depth, caps, o):
    mm = o["mm"]
    m = len(P)
    X, tris = start
    X = _tighten(X, tris, m, 6)
    if len(X) == m:
        d, _ = depth.solid(_samples(X, tris)[0], caps, o["plate"])
        return Face(X, tris, nxt, float((d < 0).mean()), False, 0.25 * mm)
    away = _nearest(P, X[m:])
    D = o["plate"]
    want = np.minimum(D, 0.7 * away)
    d, _ = depth.solid(X[m:], caps, 2.0 * D)
    bowl = float((d > -0.4 * want).mean()) > 0.3
    if bowl:
        want = np.minimum(D, 2.0 * away)
    i, j = tris.ravel(), tris[:, [1, 2, 0]].ravel()
    deg = np.maximum(np.bincount(np.r_[i, j], minlength=len(X)), 1)[:, None]

    def around(Y):
        return np.stack([np.bincount(np.r_[i, j], weights=Y[np.r_[j, i], k], minlength=len(Y))
                         for k in range(3)], 1) / deg

    def ease(Y, share, only=None):
        Z = Y + share * (around(Y) - Y)
        Z[:m] = Y[:m]
        if only is not None:
            Z[~only] = Y[~only]
        return Z

    rounds = 45
    for it in range(rounds):
        d, g = depth.solid(X[m:], caps, 2.0 * D)
        over = np.maximum(d + want, 0.0)
        if float(over.max()) < 0.03 * mm:
            break
        if it > 8:
            want = want - 0.2 * np.minimum(over, want)
        gl = np.linalg.norm(g, axis=1)
        step = np.where(gl > 0.3, 0.7 * over, 0.0)
        step = np.minimum(step, np.maximum(0.4 * D, 0.3 * np.abs(d)))
        push = np.zeros_like(X)
        push[m:] = -g / np.maximum(gl, 1e-9)[:, None] * step[:, None]
        for _ in range(3):
            soft = around(push)
            soft[:m] = 0.0
            push = np.where((np.linalg.norm(soft, axis=1) > np.linalg.norm(push, axis=1))[:, None],
                            soft, 0.5 * (push + soft))
        X = ease(X + push, 0.4 if it < rounds - 6 else 0.15)
    for _ in range(6):
        wall = Wall(X, tris, nxt)
        hit = wall.fold_tris(0.25 * mm)
        if not len(hit):
            break
        crease = np.zeros(len(X), dtype=bool)
        crease[tris[hit]] = True
        for _k in range(2):
            crease[tris[crease[tris].any(1)]] = True
        for _k in range(6):
            X = ease(X, 0.6, crease)
    S, w = _samples(X, tris)
    d, _ = depth.solid(S, caps, 2.0 * D)
    ok = d < -1e-3 * mm
    near = _nearest(P, S) < 2.5 * h0
    ok |= near & (d < min(0.5 * h0, 0.1 * mm))
    return Face(X, tris, nxt, float((w * ok).sum() / max(w.sum(), 1e-30)), bowl, 0.25 * mm)


def _follow(tris, seen, n):
    if not len(tris):
        return tris, 0
    keys = np.array([a * n + b for a, b in seen], dtype=np.int64)
    a, b = tris, tris[:, [1, 2, 0]]
    hit = np.isin(np.minimum(a, b) * np.int64(n) + np.maximum(a, b), keys).any(1)
    if not hit.any():
        return tris, 0
    new = []
    for tri in tris[hit].tolist():
        ring, first = [], None
        for e in range(3):
            x, y = tri[e], tri[(e + 1) % 3]
            ring.append(x)
            v = seen.get((x, y) if x < y else (y, x))
            if v is not None:
                if first is None:
                    first = len(ring)
                ring.append(v)
        ring = ring[first:] + ring[:first]
        new += [(ring[0], ring[z], ring[z + 1]) for z in range(1, len(ring) - 1)]
    return np.concatenate([tris[~hit], np.array(new, dtype=np.int64)]), len(new) - int(hit.sum())


def share_out(X, tris, nxt, rim_lab):
    labs = np.unique(rim_lab)
    if len(labs) == 1:
        return X, tris, np.full(len(tris), labs[0])
    pl = _sibling("partline")
    n, m = len(X), len(nxt)
    U = np.zeros((n, len(labs)))
    k = np.searchsorted(labs, rim_lab)
    U[np.arange(m), k] += 0.5
    U[nxt, k] += 0.5
    if n > m:
        free = np.arange(n) >= m
        A = pl.Rows(*pl.cot_edges(X, tris), n)
        dg = np.where(free, A.diag, 1.0)

        def mul(x):
            y = x * free[:, None]
            return np.where(free[:, None], dg[:, None] * y - A.off(y), x)

        rhs = np.where(free[:, None], A.off(U), U)
        U = pl.pcg(mul, dg, rhs, U, tol=1e-7)
    out_t, out_l = [], []
    rest = tris
    pts = [X]
    count = n
    for q in range(len(labs) - 1):
        f = U[:, q] - U[:, q + 1:].max(1)
        f[np.abs(f) < 0.03] = 0.0
        s = np.sign(f)[rest]
        mixed = (s.max(1) > 0) & (s.min(1) < 0)
        plain = rest[~mixed]
        mine = np.sign(f)[plain].sum(1) > 0
        flat = (np.sign(f)[plain] == 0).all(1)
        if flat.any():
            mine[flat] = U[plain[flat]].sum(1)[:, q] >= U[plain[flat]].sum(1)[:, q + 1:].max(1)
        out_t.append(plain[mine])
        out_l.append(np.full(int(mine.sum()), labs[q]))
        keep = [plain[~mine]]
        got, left, seen, newp, newu = [], [], {}, [], []

        def mid(a, b):
            nonlocal count
            key = (a, b) if a < b else (b, a)
            r = seen.get(key)
            if r is None:
                a, b = key
                t = f[a] / (f[a] - f[b])
                newp.append(XX[a] * (1 - t) + XX[b] * t)
                newu.append(U[a] * (1 - t) + U[b] * t)
                r = seen[key] = count
                count += 1
            return r

        XX = np.concatenate(pts) if len(pts) > 1 else pts[0]
        pts = [XX]
        for tri in rest[mixed].tolist():
            ring = []
            for e in range(3):
                a, b = tri[e], tri[(e + 1) % 3]
                ring.append((a, np.sign(f[a])))
                if f[a] * f[b] < 0:
                    ring.append((mid(a, b), 0.0))
            for side, to in ((1.0, got), (-1.0, left)):
                poly = [v for v, sg in ring if sg != -side]
                for z in range(1, len(poly) - 1):
                    to.append((poly[0], poly[z], poly[z + 1]))
        if seen:
            for z, block in enumerate(out_t[:-1]):
                out_t[z], n_new = _follow(block, seen, count)
                out_l[z] = np.r_[out_l[z], np.full(n_new, out_l[z][0] if len(out_l[z]) else 0)]
        out_t.append(np.array(got, dtype=np.int64).reshape(-1, 3))
        out_l.append(np.full(len(got), labs[q]))
        keep.append(np.array(left, dtype=np.int64).reshape(-1, 3))
        rest = np.concatenate(keep)
        if newp:
            pts.append(np.array(newp))
            U = np.concatenate([U, np.array(newu)])
    out_t.append(rest)
    out_l.append(np.full(len(rest), labs[-1]))
    return np.concatenate(pts), np.concatenate(out_t), np.concatenate(out_l)


def _loops(a, b):
    nxt = {}
    for i, x in enumerate(a.tolist()):
        nxt.setdefault(x, []).append(i)
    bl = b.tolist()
    al = a.tolist()
    left = len(al)
    out = []
    while left:
        x = next(iter(nxt))
        path, at = [], {x: 0}
        while True:
            go = nxt.get(x)
            if not go:
                return None
            i = go.pop()
            if not go:
                del nxt[x]
            left -= 1
            path.append(i)
            x = bl[i]
            if x in at:
                k = at[x]
                out.append(path[k:])
                for j in path[k + 1:]:
                    at.pop(al[j], None)
                path = path[:k]
                if not path:
                    break
            else:
                at[x] = len(path)
    return out


def _calm(fn, pairs, L, at, rounds=10):
    n = len(L)
    near = np.zeros(n, dtype=bool)
    near[at] = True
    same = pairs[L[pairs[:, 0]] == L[pairs[:, 1]]]
    for _ in range(rounds):
        m = near[same[:, 0]] | near[same[:, 1]]
        near[same[m].ravel()] = True
    pos = np.full(n, -1)
    idx = np.flatnonzero(near)
    pos[idx] = np.arange(len(idx))
    pr = pos[same]
    pr = pr[(pr >= 0).all(1)]
    N = fn[idx].copy()
    i, j = np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]]
    N[pos[at]] *= 0.05
    for _ in range(rounds):
        N = N + np.stack([np.bincount(i, weights=N[j, k], minlength=len(idx)) for k in range(3)], 1)
        N *= 0.25
    N = N[pos[at]]
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]


class Cutter:

    def __init__(self, V, T, L, part_of, depth, o, say):
        self.part_of = part_of
        self.V = V
        self.new = []
        self.nv = len(V)
        self.T, self.L, self.depth, self.o, self.say = T, L, depth, o, say
        self.n_lab = int(L.max()) + 1
        pl = _sibling("partline")
        area = pl.tri_area(V, T)
        self.area = np.bincount(L, weights=area, minlength=self.n_lab)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        a, b = T.ravel(), T[:, [1, 2, 0]].ravel()
        f = np.repeat(np.arange(len(T)), 3)
        key = np.minimum(a, b) * np.int64(len(V)) + np.maximum(a, b)
        od = np.argsort(key, kind="stable")
        ks = key[od]
        s = np.flatnonzero(ks[1:] == ks[:-1])
        e1, e2 = od[s], od[s + 1]
        x = L[f[e1]] != L[f[e2]]
        e1, e2 = e1[x], e2[x]
        e, r = np.r_[e1, e2], np.r_[e2, e1]
        n = _calm(fn, np.stack([f[od[s]], f[od[s + 1]]], 1), L, f[e])
        self.E = dict(a=a[e], b=b[e], la=L[f[e]], lb=L[f[r]], n=n)
        self.caps = {k: [] for k in range(self.n_lab)}
        self.faces = []
        self.on = {k: set() for k in range(self.n_lab)}
        self.failed = []
        self.bad = {}
        self.lenient = self.fresh = False
        self.zero = V.mean(0)
        self.lo, self.hi = np.full((self.n_lab, 3), np.inf), np.full((self.n_lab, 3), -np.inf)
        for i in range(3):
            np.minimum.at(self.lo, L, V[T[:, i]])
            np.maximum.at(self.hi, L, V[T[:, i]])
        self.vol = np.bincount(L, weights=self.cones(V, T), minlength=self.n_lab)
        self.tiny = set()

    def cones(self, V, T):
        a, b, c = V[T[:, 0]] - self.zero, V[T[:, 1]] - self.zero, V[T[:, 2]] - self.zero
        return (a * np.cross(b, c)).sum(1) / 6.0

    def crumb(self, group, labs, made=None):
        least, gap = float(self.o["least"]), float(self.o["fit_gap"])
        if least <= 0:
            return False
        rest = [k for k in labs if k not in set(group)]
        face = (0.0, 0.0)
        if made is not None:
            v = a = 0.0
            for _, f in made:
                w = float(self.cones(f.X, f.tris).sum())
                v += -w if _turned(f.tris, 0, f.nxt[0]) else w
                a += float(np.linalg.norm(np.cross(f.X[f.tris[:, 1]] - f.X[f.tris[:, 0]],
                                                   f.X[f.tris[:, 2]] - f.X[f.tris[:, 0]]), axis=1).sum() * 0.5)
            face = (v, a)
        for side, sign in ((list(group), 1.0), (rest, -1.0)):
            for one in self.split_up(side):
                d = np.sort(self.hi[one].max(0) - self.lo[one].min(0)) - gap
                if np.sqrt(max(d[2], 0.0) * max(d[1], 0.0)) < 0.9 * least:
                    return True
                if made is not None and len(one) == len(side):
                    vol = self.vol[side].sum() + sign * face[0] - 0.5 * gap * face[1]
                    if 2.0 * vol < 0.5 * float(self.o["mm"]) * (self.area[side].sum() + face[1]):
                        return True
        return False

    def points(self, ids):
        ids = np.asarray(ids)
        out = np.empty(ids.shape + (3,))
        base = ids < len(self.V)
        out[base] = self.V[ids[base]]
        at = len(self.V)
        for blk in self.new:
            m = (ids >= at) & (ids < at + len(blk))
            if m.any():
                out[m] = blk[ids[m] - at]
            at += len(blk)
        return out

    def add(self, X):
        ids = np.arange(self.nv, self.nv + len(X))
        self.new.append(np.asarray(X, dtype=np.float64))
        self.nv += len(X)
        return ids

    def groups(self, labs):
        E = self.E
        inn = np.zeros(self.n_lab, dtype=bool)
        inn[labs] = True
        m = inn[E["la"]] & inn[E["lb"]]
        pos = np.full(self.n_lab, -1)
        pos[labs] = np.arange(len(labs))
        x, y = pos[E["la"][m]], pos[E["lb"][m]]
        ln = np.linalg.norm(self.points(E["b"][m]) - self.points(E["a"][m]), axis=1)
        n = len(labs)
        W = np.bincount(x * n + y, weights=ln, minlength=n * n).reshape(n, n)
        W = 0.5 * (W + W.T)
        G = W > 0
        out = [frozenset([i]) for i in range(n)]

        def comps(skip):
            todo, res = set(range(n)) - {skip}, []
            while todo:
                st = [todo.pop()]
                c = set(st)
                while st:
                    for j in np.flatnonzero(G[st.pop()]).tolist():
                        if j in todo:
                            todo.discard(j)
                            c.add(j)
                            st.append(j)
                res.append(frozenset(c))
            return res

        for k in range(n):
            cs = comps(k)
            if len(cs) > 1:
                out += cs
        C = {i: frozenset([i]) for i in range(n)}
        M = W.copy()
        while len(C) > 2:
            ids = sorted(C)
            S = M[np.ix_(ids, ids)]
            per = S.sum(1)
            R = S / np.maximum(np.minimum(per[:, None], per[None]), 1e-30)
            np.fill_diagonal(R, -1)
            i, j = np.unravel_index(int(np.argmax(R)), R.shape)
            if R[i, j] <= 0:
                break
            i, j = ids[i], ids[j]
            M[i] += M[j]
            M[:, i] += M[:, j]
            M[i, i] = 0
            C[i] = C[i] | C.pop(j)
            out.append(C[i])
        full = frozenset(range(n))
        seen, res = set(), []
        for g in out:
            if len(g) == 0 or len(g) == n:
                continue
            h = full - g
            key = min(tuple(sorted(g)), tuple(sorted(h)))
            if key not in seen:
                seen.add(key)
                res.append([labs[i] for i in sorted(g)])
        return res

    def loops_of(self, group, labs):
        E = self.E
        a, b = np.zeros(self.n_lab, dtype=bool), np.zeros(self.n_lab, dtype=bool)
        a[group] = True
        b[labs] = True
        b &= ~a
        rows = np.flatnonzero(a[E["la"]] & b[E["lb"]])
        if not len(rows):
            return None
        lp = _loops(E["a"][rows], E["b"][rows])
        if lp is None:
            return None
        lp = [rows[np.array(q)] for q in lp]
        if any(len(q) < 3 for q in lp):
            return None
        return lp

    def rate(self, group, labs):
        lp = self.loops_of(group, labs)
        if lp is None:
            return None
        mine = float(self.area[group].sum())
        other = float(self.area[labs].sum()) - mine
        cost, cap = 0.3 * (len(self.bunches(lp)) - 1), 0.0
        mine_, rest_ = set(self.part_of[group].tolist()), set(self.part_of[[k for k in labs if k not in set(group)]].tolist())
        if mine_ & rest_:
            cost += 0.5
        for q in lp:
            P = self.points(self.E["a"][q])
            c, n, off, rad, area, per = _plane(P)
            cost += off / max(rad, 1e-30) + 0.05 * (per * per / (4 * math.pi * max(area, 1e-30)) - 1.0)
            cap += area
        cost += 0.6 * min(cap / max(min(mine, other), 1e-30), 2.0) ** 2
        return cost, lp

    def bunches(self, lp):
        E, part = self.E, self.part_of
        info = []
        for q in lp:
            P = self.points(E["a"][q])
            c, n, off, rad, area, per = _plane(P)
            info.append((P, rad, set(part[E["la"][q]].tolist()), set(part[E["lb"][q]].tolist())))
        near = []
        for i in range(len(lp)):
            for j in range(i):
                (P, ra, la, lb), (Q, rb, ma, mb) = info[i], info[j]
                if not (la & ma and lb & mb):
                    continue
                if ra > rb:
                    P, Q = Q, P
                step = max(1, len(P) // 200)
                if float(_nearest(Q, P[::step]).mean()) < 0.6 * min(ra, rb):
                    near.append((i, j))
        if not near:
            return [[q] for q in lp]
        a, b = np.array(near).T
        c = _components(len(lp), a, b)
        return [[lp[i] for i in np.flatnonzero(c == k)] for k in np.unique(c)]

    def second(self, f, trees):
        if f is None or f.folds and len(f.wall.fold_tris(0.25 * self.o["mm"])) > 0.01 * len(f.tris):
            return False
        S, w = _samples(f.X, f.tris)
        d, _ = self.depth.solid(S, trees, 2.0 * self.o["plate"])
        d = d < 0.1 * self.o["mm"]
        m, _ = self.depth.model(S)
        hurt = ~d & (m < 0)
        total = max(float(w.sum()), 1e-30)
        return float((w * d).sum()) / total >= self.o["soft"] and float((w * hurt).sum()) / total < 0.01

    def face(self, bunch, trees, mates, need):
        E = self.E
        key = hash(np.sort(np.concatenate([E["a"][q] for q in bunch])).tobytes())
        if key in self.bad:
            self.why, f = self.bad[key]
            if not self.lenient or not self.second(f, trees) or any(f.wall.crosses(w) for w in mates):
                return None
            f.trim = True
            mates.append(f.wall)
            return f
        self.fresh = True
        loops = [self.points(E["a"][q]) for q in bunch]
        P = np.concatenate(loops)
        f = make_face(loops, self.depth, trees + [(w, w.side_of(P)) for w in mates], self.o)
        if f is None or f.folds or f.inside < need:
            self.why = "%d loops: " % len(bunch) + ("no face" if f is None else "folds" if f.folds else "inside %.3f%s" % (
                f.inside, " bowl" if f.bowl else ""))
            if not mates:
                self.bad[key] = (self.why, f)
            if not self.lenient or not self.second(f, trees) or any(f.wall.crosses(w) for w in mates):
                return None
            f.trim = True
            mates.append(f.wall)
            return f
        if any(f.wall.crosses(w) for w in mates):
            self.why = "crosses"
            return None
        mates.append(f.wall)
        return f

    def cut(self, group, labs, lp):
        E = self.E
        key = (tuple(sorted(group)), len(labs))
        if key in self.tiny or self.crumb(group, labs):
            self.tiny.add(key)
            self.why = "too small"
            return False
        trees = [(self.faces[f]["wall"], side) for f, side in
                 sorted(set().union(*[self.on[k] for k in labs]))]
        made, mates, need = [], [], float(self.o["need"])
        for bunch in self.bunches(lp):
            f = None
            if len(bunch) > 1:
                f = self.face(bunch, trees, mates, need)
            if f is not None:
                made.append((bunch, f))
                continue
            for q in bunch:
                f = self.face([q], trees, mates, need)
                if f is None:
                    return False
                made.append(([q], f))
        if self.crumb(group, labs, made):
            self.tiny.add(key)
            self.why = "too thin"
            return False
        gone = np.zeros(len(E["a"]), dtype=bool)
        add = []
        for bunch, f in made:
            q, m = np.concatenate(bunch), f.m
            ids = np.concatenate([E["a"][q], self.add(f.X[m:])])
            rev = {}
            for i, r in enumerate(q.tolist()):
                rev[(int(E["b"][r]), int(E["a"][r]))] = i
            back = np.full(m, -1)
            for r in np.flatnonzero(np.isin(E["a"], E["b"][q]) & np.isin(E["b"], E["a"][q])).tolist():
                i = rev.get((int(E["a"][r]), int(E["b"][r])))
                if i is not None and E["la"][r] == E["lb"][q[i]] and E["lb"][r] == E["la"][q[i]]:
                    back[i] = r
            gone[q] = True
            gone[back[back >= 0]] = True
            num = len(self.faces)
            self.faces.append(dict(X=f.X, tris=f.tris, nxt=f.nxt, na=E["n"][q],
                                   nb=E["n"][np.maximum(back, 0)], bowl=f.bowl, inside=f.inside,
                                   ids=ids, wall=f.wall, trim=f.trim))
            share = self.faces[-1]["share"] = {}
            fwd = _turned(f.tris, 0, f.nxt[0])
            for mine in (True, False):
                lab = E["la"][q] if mine else E["lb"][q]
                X, t, tl = share_out(f.X, f.tris, f.nxt, lab)
                gid = ids
                if len(X) > len(f.X):
                    gid = np.concatenate([ids, self.add(X[len(f.X):])])
                if fwd == mine:
                    t = t[:, ::-1]
                side = -1 if fwd == mine else 1
                share[side] = (X, t, tl)
                add.append(self._sew(X, t, tl, gid, f.nxt, lab, E["n"][q] if mine else
                                     E["n"][np.maximum(back, 0)], (num, side)))
        keep = ~gone
        for k in E:
            E[k] = np.concatenate([E[k][keep]] + [d[k] for d in add])
        return True

    def _sew(self, X, t, tl, gid, nxt, rim_lab, rim_n, num):
        fn = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
        ar = 0.5 * np.linalg.norm(fn, axis=1)
        fn = fn / np.maximum(2.0 * ar, 1e-30)[:, None]
        g = gid[t]
        cone = self.cones(X, t)
        for k in np.unique(tl).tolist():
            s = tl == k
            x = X[t[s]].reshape(-1, 3)
            self.lo[k], self.hi[k] = np.minimum(self.lo[k], x.min(0)), np.maximum(self.hi[k], x.max(0))
            self.vol[k] += float(cone[s].sum())
            self.caps[k].append(g[s])
            self.area[k] += float(ar[s].sum())
            self.on[k].add(num)
        a, b = t.ravel(), t[:, [1, 2, 0]].ravel()
        f = np.repeat(np.arange(len(t)), 3)
        n = np.int64(len(X))
        key = np.minimum(a, b) * n + np.maximum(a, b)
        o = np.argsort(key, kind="stable")
        ks = key[o]
        s = np.flatnonzero(ks[1:] == ks[:-1])
        e1, e2 = o[s], o[s + 1]
        x = tl[f[e1]] != tl[f[e2]]
        e1, e2 = e1[x], e2[x]
        e, r = np.r_[e1, e2], np.r_[e2, e1]
        d = dict(a=gid[a[e]], b=gid[b[e]], la=tl[f[e]], lb=tl[f[r]], n=fn[f[e]])
        one = np.r_[ks[1:] != ks[:-1], True] & np.r_[True, ks[1:] != ks[:-1]]
        i = o[one]
        edge = np.where(nxt[a[i]] == b[i], a[i], b[i])
        other = rim_lab[edge]
        x = tl[f[i]] != other
        i, edge, other = i[x], edge[x], other[x]
        if len(i):
            d = dict(a=np.r_[d["a"], gid[a[i]], gid[b[i]]], b=np.r_[d["b"], gid[b[i]], gid[a[i]]],
                     la=np.r_[d["la"], tl[f[i]], other], lb=np.r_[d["lb"], other, tl[f[i]]],
                     n=np.concatenate([d["n"], fn[f[i]], rim_n[edge]]))
        return d

    def split_up(self, labs):
        inn = np.zeros(self.n_lab, dtype=bool)
        inn[labs] = True
        m = inn[self.E["la"]] & inn[self.E["lb"]]
        c = _components(self.n_lab, self.E["la"][m], self.E["lb"][m])
        out = {}
        for k in labs:
            out.setdefault(int(c[k]), []).append(k)
        return list(out.values())

    def one_cut(self, labs, rated, todo):
        for self.lenient in (False, True):
            left = int(self.o["more" if self.lenient else "tries"])
            for cost, g, lp in rated:
                if left <= 0:
                    break
                self.fresh = False
                if self.cut(g, labs, lp):
                    self.log.append(("soft" if self.lenient else "cut", round(cost, 3), g, len(lp)))
                    rest = [k for k in labs if k not in set(g)]
                    todo += self.split_up(rest) + self.split_up(list(g))
                    self.lenient = False
                    return g
                left -= self.fresh
                if not self.lenient:
                    self.log.append(("no", round(cost, 3), g, len(lp), self.why))
        self.lenient = False
        return None

    def run(self):
        todo = self.split_up(list(range(self.n_lab)))
        total, done = self.n_lab, 0
        solids = []
        self.log = []
        while todo:
            labs = todo.pop()
            if len(set(self.part_of[labs].tolist())) == 1:
                solids.append(labs)
                done += len(labs)
                continue
            self.say(done / total, "Cutting piece %d of %d" % (done + 1, total))
            rated = []
            for g in self.groups(labs):
                r = self.rate(g, labs)
                if r is not None:
                    rated.append((r[0], g, r[1]))
            rated.sort(key=lambda x: x[0])
            if self.one_cut(labs, rated, todo) is None:
                self.failed.append(labs)
                solids.append(labs)
                done += len(labs)
        return solids


def _along(X, nxt, seg, reach, most=60):
    h = float(np.median(seg)) or 1.0
    prv = np.empty_like(nxt)
    prv[nxt] = np.arange(len(nxt))
    for _ in range(int(np.clip((reach / h) ** 2, 2, most))):
        X = 0.25 * X[prv] + 0.5 * X + 0.25 * X[nxt]
    return X


def _around(X, i, j):
    deg = np.maximum(np.bincount(np.r_[i, j], minlength=len(X)), 1)[:, None]
    return np.stack([np.bincount(np.r_[i, j], weights=X[np.r_[j, i], k], minlength=len(X))
                     for k in range(3)], 1) / deg


def sheet(face, gap, rough):
    X, t, nxt = face["X"], face["tris"], face["nxt"]
    m = len(nxt)
    prv = np.empty_like(nxt)
    prv[nxt] = np.arange(m)
    seg = np.linalg.norm(X[nxt] - X[:m], axis=1)
    i, j = t.ravel(), t[:, [1, 2, 0]].ravel()
    rounds = int(np.clip(((1.5 * gap + rough) / max(float(np.median(seg)), 1e-9)) ** 2, 4, 60))
    Y = X
    for _ in range(rounds):
        Z = 0.5 * Y + 0.5 * _around(Y, i, j)
        Z[:m] = 0.25 * Y[prv] + 0.5 * Y[:m] + 0.25 * Y[nxt]
        Y = Z
    D = Y - X
    D *= np.minimum(1.0, 0.3 * gap / np.maximum(np.linalg.norm(D, axis=1), 1e-30))[:, None]
    X = X + D
    P = X[:m]
    tan = P[nxt] - P[prv]
    tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-30)[:, None]
    na, nb = (_along(face[k] + face[k][prv], nxt, seg, 0.5 * gap + 3.0 * rough) for k in ("na", "nb"))
    na, nb = (v / np.maximum(np.linalg.norm(v, axis=1), 1e-30)[:, None] for v in (na, nb))
    out = na + nb
    wide = 0.5 * np.linalg.norm(out, axis=1)
    out -= (out * tan).sum(1)[:, None] * tan
    ln = np.linalg.norm(out, axis=1)
    N = _vert_normals(X, t, len(X))
    fwd = _turned(t, 0, nxt[0])
    on = np.cross(tan, N[:m]) * (1.0 if fwd else -1.0)
    out = np.where((ln > 0.15)[:, None], out / np.maximum(ln, 1e-9)[:, None], on)
    far = np.clip(0.5 * gap / np.maximum(wide, 0.05) * 1.25 + 0.2 * gap + 0.2 * rough,
                  0.0, 3.0 * gap + 0.4 * rough)
    far = _along(far, nxt, seg, gap)
    n = len(X)
    rings, tris = [X], [t]
    prev = np.arange(m)
    for k, share in enumerate((0.4, 1.0)):
        ring = np.arange(n + k * m, n + (k + 1) * m)
        rings.append(P + out * (share * far)[:, None])
        a, b, c, e = prev, prev[nxt], ring[nxt], ring
        if fwd:
            tris += [np.stack([b, a, e], 1), np.stack([b, e, c], 1)]
        else:
            tris += [np.stack([a, b, e], 1), np.stack([b, c, e], 1)]
        prev = ring
    Y, t2 = np.concatenate(rings), np.concatenate(tris)
    nn = _vert_normals(Y, t2, len(Y))
    i, j = t2.ravel(), t2[:, [1, 2, 0]].ravel()
    for _ in range(rounds):
        nn = nn + _around(nn, i, j)
        nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-30)[:, None]
    fn = np.cross(Y[t2[:, 1]] - Y[t2[:, 0]], Y[t2[:, 2]] - Y[t2[:, 0]])
    fl = np.linalg.norm(fn, axis=1)
    fn /= np.maximum(fl, 1e-30)[:, None]
    cs = np.zeros(len(Y))
    cw = np.zeros(len(Y))
    for k in range(3):
        cs += np.bincount(t2[:, k], weights=(fn * nn[t2[:, k]]).sum(1) * fl, minlength=len(Y))
        cw += np.bincount(t2[:, k], weights=fl, minlength=len(Y))
    r = 0.5 * gap / np.clip(cs / np.maximum(cw, 1e-30), 0.6, 1.0)
    k = len(Y)
    a, b = prev, prev[nxt]
    if fwd:
        a, b = b, a
    T = np.concatenate([t2, t2[:, ::-1] + k, np.stack([a, b, b + k], 1), np.stack([a, b + k, a + k], 1)])
    x, y = T.ravel(), T[:, [1, 2, 0]].ravel()
    if not np.array_equal(np.unique(x * np.int64(2 * k) + y), np.unique(y * np.int64(2 * k) + x)):
        s = len(t2)
        T[2 * s:] = T[2 * s:, ::-1]
    return np.concatenate([Y + nn * r[:, None], Y - nn * r[:, None]]), T


def _together(tools, trees):
    from mathutils.bvhtree import BVHTree
    sets = []
    for tool in tools:
        k = id(tool)
        if k not in trees:
            trees[k] = (BVHTree.FromPolygons(tool[0].tolist(), tool[1].tolist()),
                        tool[0].min(0), tool[0].max(0))
        t, lo, hi = trees[k]
        for one in sets:
            if not any((lo <= trees[id(q)][2]).all() and (hi >= trees[id(q)][1]).all()
                       and t.overlap(trees[id(q)][0]) for q in one):
                one.append(tool)
                break
        else:
            sets.append([tool])
    out = []
    for one in sets:
        at = np.cumsum([0] + [len(v) for v, _ in one])
        out.append((np.concatenate([v for v, _ in one]),
                    np.concatenate([t + a for (_, t), a in zip(one, at)])))
    return out


class Bench:

    @_main_thread
    def __init__(self):
        import bpy
        self.bpy = bpy
        self.scene = bpy.data.scenes.new("vc_cut")

    def _ob(self, name, V, T, src):
        bpy = self.bpy
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", np.asarray(V, dtype=np.float32).ravel())
        me.loops.add(3 * len(T))
        me.loops.foreach_set("vertex_index", np.asarray(T, dtype=np.int32).ravel())
        me.polygons.add(len(T))
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(T), 3, dtype=np.int32))
        a = me.attributes.new("vc_src", 'INT', 'FACE')
        a.data.foreach_set("value", np.asarray(src, dtype=np.int32))
        me.update(calc_edges=True)
        ob = bpy.data.objects.new(name, me)
        self.scene.collection.objects.link(ob)
        return ob

    def minus(self, V, T, src, tools):
        return self.change(V, T, src, [('DIFFERENCE', v, t, -1) for v, t in tools])

    def make(self, solid):
        _, V, T = solid[0]
        if len(solid) == 1:
            return V, T
        return self.change(V, T, np.zeros(len(T)), [('UNION' if s == "+" else 'DIFFERENCE', v, t, 0)
                                                    for s, v, t in solid[1:]])[:2]

    @_main_thread
    def change(self, V, T, src, steps):
        bpy = self.bpy
        obs = [self._ob("vc_piece", V, T, src)]
        try:
            for how, tv, tt, tag in steps:
                tool = self._ob("vc_tool", tv, tt, np.broadcast_to(tag, len(tt)))
                obs.append(tool)
                md = obs[0].modifiers.new("vc", 'BOOLEAN')
                md.operation, md.solver, md.object = how, 'MANIFOLD', tool
            with bpy.context.temp_override(scene=self.scene, view_layer=self.scene.view_layers[0]):
                dg = bpy.context.evaluated_depsgraph_get()
                dg.update()
            ev = obs[0].evaluated_get(dg)
            me = ev.to_mesh()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            co = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            tri = np.empty(nt * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tri)
            pol = np.empty(nt, dtype=np.int32)
            me.loop_triangles.foreach_get("polygon_index", pol)
            s = np.full(len(me.polygons), -1, dtype=np.int32)
            at = me.attributes.get("vc_src")
            if at is not None and len(at.data) == len(s):
                at.data.foreach_get("value", s)
            ev.to_mesh_clear()
        finally:
            for ob in obs:
                me_ = ob.data
                bpy.data.objects.remove(ob)
                bpy.data.meshes.remove(me_)
        return (co.reshape(-1, 3).astype(np.float64), tri.reshape(-1, 3).astype(np.int64),
                s[pol].astype(np.int64) if nt else np.zeros(0, np.int64))

    @_main_thread
    def close(self):
        self.bpy.data.scenes.remove(self.scene)


def _bodies(V, T, c, voids=()):
    _, c = np.unique(c, return_inverse=True)
    n = int(c.max()) + 1
    P = V - V.mean(0)
    vol = np.bincount(c, weights=(P[T[:, 0]] * np.cross(P[T[:, 1]], P[T[:, 2]])).sum(1), minlength=n) / 6.0
    if n == 1:
        return vol, c
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(3):
        np.minimum.at(lo, c, V[T[:, k]])
        np.maximum.at(hi, c, V[T[:, k]])
    to = np.arange(n)
    solid = np.flatnonzero(vol > 0)
    whole = vol.copy()
    trees = []
    if len(voids) and (vol < 0).any():
        from mathutils.bvhtree import BVHTree
        trees = [BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True) for v, t in voids]
    tol = 1e-4 * float((V.max(0) - V.min(0)).max())

    def real(q):
        P = V[T[c == q]].mean(1)
        P = P[::max(1, len(P) // 200)].tolist()
        return any(sum(t.find_nearest(x, tol)[0] is not None for x in P) > 0.5 * len(P) for t in trees)

    for q in np.flatnonzero(vol <= 0):
        home = solid[(lo[solid] <= lo[q]).all(1) & (hi[solid] >= hi[q]).all(1)]
        if len(home) and not real(q):
            home = home[:0]
        to[q] = home[np.argmin(vol[home])] if len(home) else -1
        if len(home):
            whole[to[q]] += vol[q]
        whole[q] = 0.0
    return whole, to[c]


def _sweep(V, T, src, dust):
    c = _components(len(V), np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[T[:, 0]]
    ids, c = np.unique(c, return_inverse=True)
    if len(ids) == 1:
        return V, T, src
    P = V - V.mean(0)
    vol = np.abs(np.bincount(c, weights=(P[T[:, 0]] * np.cross(P[T[:, 1]], P[T[:, 2]])).sum(1))) / 6.0
    keep = vol >= dust
    keep[np.argmax(vol)] = True
    m = keep[c]
    used, inv = np.unique(T[m], return_inverse=True)
    return V[used], inv.reshape(-1, 3), src[m]


def _islands(T, L, V, least):
    pl = _sibling("partline")
    pairs, ev = pl.adjacency(T, len(V))
    area = pl.tri_area(V, T)
    ln = np.linalg.norm(V[ev[:, 0]] - V[ev[:, 1]], axis=1)
    L = L.copy()
    parts0 = set(np.unique(L).tolist())
    while True:
        a, b = pairs[:, 0], pairs[:, 1]
        same = L[a] == L[b]
        c = _components(len(T), a[same], b[same])
        _, c = np.unique(c, return_inverse=True)
        n = int(c.max()) + 1
        size = np.bincount(c, weights=area, minlength=n)
        lab = np.zeros(n, dtype=np.int64)
        lab[c] = L
        x, y = c[a], c[b]
        m = x != y
        x, y, w = np.r_[x[m], y[m]], np.r_[y[m], x[m]], np.r_[ln[m], ln[m]]
        k = size[x] < least
        k &= (size[y] > size[x]) | ((size[y] == size[x]) & (y > x))
        if not k.any():
            break
        key, inv = np.unique(x[k] * np.int64(n) + y[k], return_inverse=True)
        tot = np.bincount(inv, weights=w[k])
        o = np.lexsort((tot, key // n))
        s = (key // n)[o]
        last = np.r_[s[1:] != s[:-1], True]
        to = lab.copy()
        to[s[last]] = lab[(key % n)[o][last]]
        if np.array_equal(to, lab):
            break
        L = to[c]
    return c, lab, len(parts0 - set(np.unique(L).tolist()))


def _tri_bodies(V, T):
    c = _components(len(V), np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[T[:, 0]]
    return np.unique(c, return_inverse=True)[1].reshape(-1)


def _area(V, T):
    a = V[T[:, 0]]
    return float(np.linalg.norm(np.cross(V[T[:, 1]] - a, V[T[:, 2]] - a), axis=1).sum() * 0.5)


def fuse_bodies(V, T, L, kept, least, most=300):
    c = _tri_bodies(V, T)
    n = int(c.max()) + 1
    if n < 2 or n > most:
        return V, T, L, kept, 0, 0
    order = np.argsort(c, kind="stable")
    at = np.searchsorted(c[order], np.arange(n + 1))
    body = []
    for k in range(n):
        f = order[at[k]:at[k + 1]]
        used, t = np.unique(T[f], return_inverse=True)
        v, t = V[used], t.reshape(-1, 3)
        body.append(dict(f=f, v=v, t=t, lo=v.min(0), hi=v.max(0), vol=signed_volume(v, t)))
    solid = sorted((b for b in body if b["vol"] > 0), key=lambda b: -b["vol"])
    hollow = [b for b in body if b["vol"] <= 0]
    groups = []
    for b in solid:
        hit = [g for g in groups if any((b["lo"] <= q["hi"]).all() and (b["hi"] >= q["lo"]).all() for q in g)]
        one = [q for g in hit for q in g] + [b]
        groups = [g for g in groups if not any(g is h for h in hit)] + [sorted(one, key=lambda b: -b["vol"])]
    if all(len(g) == 1 for g in groups):
        out, fused = [(b["v"], b["t"], b["f"]) for b in solid], 0
    else:
        out, fused = [], 0
        bench = Bench()
        try:
            for g in groups:
                if len(g) == 1:
                    out.append((g[0]["v"], g[0]["t"], g[0]["f"]))
                    continue
                sets = []
                for b in g[1:]:
                    for s in sets:
                        if not any((b["lo"] <= q["hi"]).all() and (b["hi"] >= q["lo"]).all() for q in s):
                            s.append(b)
                            break
                    else:
                        sets.append([b])
                steps = []
                for s in sets:
                    up = np.cumsum([0] + [len(b["v"]) for b in s])
                    steps.append(('UNION', np.concatenate([b["v"] for b in s]),
                                  np.concatenate([b["t"] + a for b, a in zip(s, up)]),
                                  np.concatenate([b["f"] for b in s])))
                v, t, f = bench.change(g[0]["v"], g[0]["t"], g[0]["f"], steps)
                whole = sum(b["vol"] for b in g)
                got = signed_volume(v, t) if len(t) else 0.0
                if len(t) and open_edges(t, len(v)):
                    v, t, _ = unpinch(v, t)
                    v, t, f = undouble(v, t, f)
                if not len(t) or open_edges(t, len(v)) or (f < 0).any() or not g[0]["vol"] * 0.98 < got < whole * 1.02:
                    out += [(b["v"], b["t"], b["f"]) for b in g]
                    continue
                m = _tri_bodies(v, t)
                fused += len(g) - 1
                for k in range(int(m.max()) + 1):
                    used, tk = np.unique(t[m == k], return_inverse=True)
                    v1, t1, f1 = v[used], tk.reshape(-1, 3), f[m == k]
                    own = np.unique(c[f1])
                    if len(own) == 1 and k and len(f1) >= 0.98 * len(body[own[0]]["f"]):
                        fused -= 1
                    elif len(own) > 1 and _area(v1, t1) >= (1 - 1e-5) * sum(
                            _area(body[q]["v"], body[q]["t"]) for q in own):
                        fused -= len(own) - 1
                        out += [(body[q]["v"], body[q]["t"], body[q]["f"]) for q in own]
                        continue
                    elif signed_volume(v1, t1) < 0.02 * g[0]["vol"] and len(np.unique(m)) > 1 and (
                            np.sort(v1.max(0) - v1.min(0))[1] < least):
                        continue
                    out.append((v1, t1, f1))
        finally:
            bench.close()
    lost, keep = 0, []
    big = max(range(len(out)), key=lambda i: signed_volume(out[i][0], out[i][1])) if out else -1
    for i, (v, t, f) in enumerate(out):
        d = np.sort(v.max(0) - v.min(0))
        if i != big and np.sqrt(d[2] * d[1]) < least:
            lost += 1
        else:
            keep.append((v, t, f))
    if not fused and not lost:
        return V, T, L, kept, 0, 0
    keep += [(b["v"], b["t"], b["f"]) for b in hollow]
    up = np.cumsum([0] + [len(v) for v, _, _ in keep])
    f = np.concatenate([q[2] for q in keep])
    return (np.concatenate([q[0] for q in keep]), np.concatenate([q[1] + a for q, a in zip(keep, up)]),
            L[f], kept[f], fused, lost)


def _hollows(V, T, L, kept):
    c = _components(len(V), np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[T[:, 0]]
    ids = np.unique(c)
    if len(ids) == 1:
        return V, T, L, kept, []
    out, keep = [], np.ones(len(T), dtype=bool)
    vol = {k: signed_volume(V, T[c == k]) for k in ids.tolist()}
    if max(vol.values()) <= 0:
        return V, T, L, kept, []
    for k, v in vol.items():
        if v < 0:
            m = c == k
            used, inv = np.unique(T[m], return_inverse=True)
            out.append((V[used], inv.reshape(-1, 3)[:, ::-1].copy()))
            keep[m] = False
    return V, T[keep], L[keep], kept[keep], out


def split_seams(V, T, L, opts=None, progress=None):
    o = dict(DEFAULTS)
    o.update(opts or {})
    mm = float(o["mm"])
    say = progress or (lambda f, t: None)
    V0 = np.asarray(V, dtype=np.float64)
    T0 = np.asarray(T, dtype=np.int64)
    L0 = np.asarray(L, dtype=np.int64)
    warnings = []

    say(0.01, "Reading the mesh")
    V0, T0, kept = weld(V0, T0)
    for use in (once, lambda t: fins(t, len(V0))):
        use = use(T0)
        T0, kept = T0[use], kept[use]
    L0 = L0[kept]
    n_real = len(T0)
    V0, T0, L0, holes, n_open = close_holes(V0, T0, L0)
    if holes:
        warnings.append("The model had %d hole%s (%d open edges); %s closed for the cut."
                        % (holes, "" if holes == 1 else "s", n_open,
                           "it was" if holes == 1 else "they were"))
    ids, Lc = np.unique(L0, return_inverse=True)
    Lc = Lc.reshape(-1).astype(np.int64)
    V1, T1, left_open = unpinch(V0, T0)
    if left_open:
        turned = same_way(V0, T0)
        V2, T2, n = unpinch(V0, turned)
        if n < left_open:
            V1, T1, left_open = V2, T2, n
    if signed_volume(V1, T1) < 0:
        T1 = T1[:, ::-1].copy()
    V0, T0 = V1, T1
    kept = np.r_[kept, np.full(len(T0) - n_real, -1)]

    def none(text):
        warnings.append(text)
        return dict(parts=[], pins=[], seams=[], warnings=warnings, connectors=[],
                    fit=dict(gap=0.0, relief=0.0, faces=0, trimmed=0, skins=0),
                    grid=dict(voxel=0.0))

    if left_open:
        return none("The model is not closed (%d bad edges), so it cannot be cut cleanly. Run "
                    "Clean tab > Prep New Model first, or use Cut Style: Keep the Mesh." % left_open)

    least = float(o["least"])
    V0, T0, Lc, kept, fused, lost = fuse_bodies(V0, T0, Lc, kept, least)
    if fused:
        warnings.append("%d separate bod%s stuck in the model: fused with it, so the pieces do not run "
                        "into each other." % (fused, "y was" if fused == 1 else "ies were"))
    if lost:
        warnings.append("%d loose crumb%s that touched nothing %s left out." % (
            lost, "" if lost == 1 else "s", "was" if lost == 1 else "were"))
    V0, T0, Lc, kept, voids = _hollows(V0, T0, Lc, kept)
    joined = 0
    if least > 0:
        pt = _sibling("parttidy")
        surf = pt.Surface(V0, T0)
        same = Lc[surf.f1] == Lc[surf.f2]
        Lc, joined, _ = pt.join_small(surf, Lc, least, _components(len(T0), surf.f1[same], surf.f2[same]), mm)
    if joined:
        warnings.append("%d spot%s under %g mm stayed with the part next to %s." % (
            joined, "" if joined == 1 else "s", round(least / mm, 1), "it" if joined == 1 else "them"))
    line = _sibling("partline").smooth_line(V0, T0, Lc, lambda f, t: say(0.02 + 0.16 * f, t))
    V1, T1, par = line["V"], line["T"], line["parent"]
    lab, part_of, small = _islands(T1, line["L"], V1, float(o["min_area"]) * mm * mm)
    if small:
        warnings.append("%d part%s too small to print as a piece and stayed with the part "
                        "next to %s." % (small, " was" if small == 1 else "s were",
                                         "it" if small == 1 else "them"))
    say(0.19, "Measuring the solid")
    depth = Depth(V0, T0, o["grid"], o["max_cells"], 2.0 * o["plate"])

    cutter = Cutter(V1, T1, lab, part_of, depth, o, lambda f, t: say(0.22 + 0.48 * f, t))
    solids = cutter.run()
    if cutter.failed:
        n = sum(len(set(part_of[s].tolist())) for s in cutter.failed)
        warnings.append("%d parts are too small or thin for a piece, or have no clean cut, and stayed together "
                        "(%d piece%s)." % (n, len(cutter.failed), "" if len(cutter.failed) == 1 else "s"))

    gap = float(o["fit_gap"])
    AV = np.concatenate([V1] + cutter.new) if cutter.new else V1
    order = np.argsort(lab, kind="stable")
    at = np.searchsorted(lab[order], np.arange(cutter.n_lab + 1))
    sheets, trees = {}, {}
    parts = []
    bench = Bench() if (gap > 0 and cutter.faces) or voids or any(f["trim"] for f in cutter.faces) else None
    flakes = 0
    try:
        for num, labs in enumerate(solids):
            say(0.70 + 0.29 * num / len(solids), "Making the gap: piece %d of %d" % (num + 1, len(solids)))
            own = np.concatenate([order[at[k]:at[k + 1]] for k in labs])
            cap = [c for k in labs for c in cutter.caps[k]]
            T2 = np.concatenate([T1[own]] + cap)
            src = np.r_[own, np.full(len(T2) - len(own), -1)]
            used, inv = np.unique(T2, return_inverse=True)
            vv, tt, _ = unpinch(AV[used], inv.reshape(-1, 3))
            faces = sorted({f for k in labs for f, _ in cutter.on[k]})
            tools = []
            for f in faces if gap > 0 else ():
                if f not in sheets:
                    sheets[f] = sheet(cutter.faces[f], gap, line.get("h", 0.0))
                tools.append(sheets[f])
            lo, hi = vv.min(0), vv.max(0)
            tools += [h for h in voids if (h[0].min(0) < hi).all() and (h[0].max(0) > lo).all()]
            steps = [('DIFFERENCE', v, t, -1) for v, t in _together(tools, trees)] if tools else []
            if any(cutter.faces[f]["trim"] for f in faces):
                steps.insert(0, ('INTERSECT', V0, T0, -1))
            if steps:
                vv, tt, src = bench.change(vv, tt, src, steps)
            if not len(tt):
                warnings.append("A part thinner than the gap was left out.")
                continue
            comp = _components(len(vv), np.r_[tt[:, 0], tt[:, 1]], np.r_[tt[:, 1], tt[:, 2]])
            vols, body = _bodies(vv, tt, comp[tt[:, 0]], voids)
            whole = float(np.abs(vols).sum()) or 1.0
            best = max(labs, key=lambda k: cutter.area[k])
            for q in np.argsort(-vols, kind="stable").tolist():
                vol = float(vols[q])
                if vol <= 0 or (len(vols) > 1 and vol < float(o["crumb"]) * whole and vol < 0.5 * mm ** 3):
                    continue
                m = body == q
                if len(vols) > 1 and vol < 0.5 * whole and least > 0:
                    x = vv[np.unique(tt[m])]
                    d = np.sort(x.max(0) - x.min(0))
                    if np.sqrt(d[2] * d[1]) < least or d[0] < 0.4 * mm:
                        flakes += 1
                        continue
                used, inv = np.unique(tt[m], return_inverse=True)
                v3, t3, s3 = vv[used], inv.reshape(-1, 3), src[m]
                n_op = open_edges(t3, len(v3))
                if n_op:
                    v3, t3, _ = unpinch(v3, t3)
                    v3, t3, s3 = undouble(v3, t3, s3)
                v3, t3, s3 = _sweep(v3, t3, s3, 0.05 * mm ** 3)
                n_op = open_edges(t3, len(v3))
                org = np.where(s3 < 0, -1, kept[par[np.maximum(s3, 0)]])
                cut = s3 < 0
                parts.append(dict(verts=v3, tris=t3, label=int(ids[part_of[best]]), volume=vol, solid=num,
                                  cut=cut, plug=np.zeros(len(t3), dtype=bool),
                                  skin=np.zeros(len(t3), dtype=bool), orig=org,
                                  caps=[], open_edges=n_op, loops=[]))
    finally:
        if bench is not None:
            bench.close()
    if flakes:
        warnings.append("%d flake%s too small to print %s left out." % (
            flakes, "" if flakes == 1 else "s", "was" if flakes == 1 else "were"))
    seams = [dict(a=0, b=0, connector="NONE", skipped="", area=0.0, bowl=f["bowl"]) for f in cutter.faces]
    res = dict(parts=parts, pins=[], loose=[], seams=seams, warnings=warnings, connectors=[], opts=o,
                fit=dict(gap=gap, relief=0.0, faces=len(seams) if gap else 0, trimmed=0, skins=0),
                line=dict(V=V1, T=T1, L=ids[part_of[lab]], parent=par, moved=line["moved"]),
                grid=dict(voxel=depth.h), log=cutter.log, joined=[len(set(part_of[s].tolist())) for s in cutter.failed],
                faces=cutter.faces, depth=depth,
                walls=[sorted(set().union(*[cutter.on[k] for k in s])) for s in solids],
                solid_of=np.array([n for _, n in sorted((k, n) for n, s in enumerate(solids) for k in s)]))
    if o.get("connector", "NONE") != "NONE" or o.get("feet"):
        join_up(res, o, None, lambda f, t: say(0.90 + 0.10 * f, t))
    else:
        for p in parts:
            p["caps"] = _caps(p["verts"], p["tris"], p["cut"])
    say(1.0, "Done")
    return res


def join_up(res, opts=None, want=None, progress=None):
    pj, pf = _sibling("partjoint"), _sibling("partfoot")
    say = progress or (lambda f, t: None)
    o = dict(pj.DEFAULTS)
    o.update(res["opts"])
    o.update(opts or {})
    o["fit_gap"] = res["fit"]["gap"]
    if o["feet"]:
        o["peg_on"] = "big"
    bare = res.setdefault("bare", res["parts"])
    faces = res["faces"]
    say(0.0, "Finding room for the joints")
    if res.get("contacts") is None:
        res["contacts"] = pj.contacts(faces, res["solid_of"], bare)
    walls = [[(f, faces[f]["wall"], s) for f, s in res["walls"][p["solid"]]] for p in bare]
    placer = pj.Placer(res["depth"], walls, [p["volume"] for p in bare], o)
    placed, based, seams = pj.plan(
        res["contacts"], placer, o, want, {i for i, f in enumerate(faces) if f["bowl"]},
        lambda c: pf.make(c, faces[c.face], bare, placer, o))
    jobs = [([], [], [], []) for _ in bare]
    stands = [[] for _ in bare]
    loose = []
    for f, _ in based:
        jobs[f.b][0].append(pj.moved(f.cut, f.M, f.c))
        jobs[f.a][1].append(pj.moved(f.add, f.M, f.c))
    for g in placed:
        j, M, c = g["joint"], g["M"], g["c"]
        for piece, cut, add in ((g["a"], j.cut_a, j.add_a), (g["b"], j.cut_b, j.add_b)):
            if cut:
                jobs[piece][2].append(pj.moved(cut, M, c))
            if add:
                jobs[piece][3].append(pj.moved(add, M, c))
                stands[piece].append((c, j.foot))
        for solid, axis in j.loose:
            loose.append((pj.moved(solid, M, c), M @ np.asarray(axis, dtype=float), g["seam"]))
    old = res.get("signs") or [None] * len(bare)
    signs, parts, changed = [], [], []
    bench = Bench()
    try:
        for i, p in enumerate(bare):
            say(0.2 + 0.8 * i / len(bare), "Joints: piece %d of %d" % (i + 1, len(bare)))
            h = hashlib.sha1()
            for k, job in enumerate(jobs[i]):
                for solid in job:
                    for sg, v, t in solid:
                        h.update(b"%d%s" % (k, sg.encode()))
                        h.update(np.round(v, 5).tobytes())
            signs.append(h.hexdigest())
            if signs[i] == old[i]:
                parts.append(res["parts"][i])
                continue
            changed.append(i)
            parts.append(_joined(bench, p, jobs[i], stands[i], float(o["mm"])))
        res["loose"] = []
        for solid, axis, s in loose:
            V, T = bench.make(solid)
            res["loose"].append(dict(verts=V, tris=T, axis=axis, seam=s, open_edges=open_edges(T, len(V))))
    finally:
        bench.close()
    res.update(parts=parts, signs=signs, seams=seams, joint_opts=o)
    return changed


def _joined(bench, p, job, stands, mm):
    V, T, src = p["verts"], p["tris"], np.arange(len(p["tris"]))
    steps, trees, hold = [], {}, []
    for k, (how, tag) in enumerate((('DIFFERENCE', -1), ('UNION', -1), ('DIFFERENCE', -2), ('UNION', -2))):
        tools = [bench.make(solid) for solid in job[k]]
        hold.append(tools)
        steps += [(how, v, t, tag) for v, t in _together(tools, trees)]
    if not steps:
        return dict(p, caps=_caps(V, T, p["cut"]))
    V, T, src = bench.change(V, T, src, steps)
    if open_edges(T, len(V)):
        V, T, _ = unpinch(V, T)
        V, T, src = undouble(V, T, src)
    V, T, src = _sweep(V, T, src, 0.05 * mm ** 3)
    was = np.maximum(src, 0)
    cut, plug = np.where(src < 0, True, p["cut"][was]), src == -2
    return dict(p, verts=V, tris=T, cut=cut, plug=plug, orig=np.where(src < 0, -1, p["orig"][was]),
                skin=np.zeros(len(T), dtype=bool), volume=signed_volume(V, T), open_edges=open_edges(T, len(V)),
                caps=_caps(V, T, cut & ~plug, stands))


def _caps(verts, tris, cut, pegs=()):
    idx = np.flatnonzero(cut)
    if not len(idx):
        return []
    t = tris[idx]
    n = np.cross(verts[t[:, 1]] - verts[t[:, 0]], verts[t[:, 2]] - verts[t[:, 0]]) * 0.5
    area = np.linalg.norm(n, axis=1)
    un = n / np.maximum(area, 1e-30)[:, None]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    f = np.tile(np.arange(len(t)), 3)
    key = e.min(1) * (int(tris.max()) + 1) + e.max(1)
    o = np.argsort(key, kind="stable")
    ks, fs = key[o], f[o]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    fa, fb = fs[same], fs[same + 1]
    m = (un[fa] * un[fb]).sum(1) > 0.866
    comp = _components(len(t), fa[m], fb[m])
    mids = verts[t].mean(1)
    big = np.bincount(comp, weights=area)
    out = []
    for c in np.argsort(-big)[:12].tolist():
        s = comp == c
        a = float(area[s].sum())
        v = n[s].sum(0)
        ln = float(np.linalg.norm(v))
        if a <= 0 or ln <= 0:
            continue
        flat, peg = bool(ln > 0.97 * a), False
        if pegs and flat:
            from mathutils.bvhtree import BVHTree
            tree = BVHTree.FromPolygons(verts.tolist(), t[s].tolist(), all_triangles=True)
            peg = any(tree.find_nearest(p.tolist(), 1.3 * r)[0] is not None for p, r in pegs)
        out.append(dict(normal=v / ln, area=a, flat=flat, peg=peg,
                        centre=(mids[s] * area[s][:, None]).sum(0) / a))
    return out
