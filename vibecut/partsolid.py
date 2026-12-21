import math

import numpy as np

try:
    import openvdb as _vdb
except Exception:
    _vdb = None


def available():
    return _vdb is not None


DEFAULTS = dict(
    voxel=0.0,
    grid=360,
    voxel_min=0.08,
    max_cells=90e6,
    thin=0.45,
    wide=True,
    plate=1.2,
    fit_gap=0.0,
    relief=0.0,
    crumb=0.02,
    min_volume=0.0,
    connector="PEG",
    peg_fill=0.45, peg_min_r=0.75, peg_max_r=5.0, peg_len=1.2, clearance=0.15, wall=1.2,
    segs=32, magnet_r=3.0, magnet_h=2.0, ball_snap=0.05, ball_min_r=1.25, peg_on="small",
)

BLUR = 2
SIGMA = math.sqrt(BLUR / 2.0)


def _blur(a, passes=BLUR):
    t = np.empty_like(a)
    for _ in range(passes):
        for ax in range(3):
            if a.shape[ax] < 3:
                continue
            lo = [slice(None)] * 3
            mid = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[ax], mid[ax], hi[ax] = slice(0, -2), slice(1, -1), slice(2, None)
            lo, mid, hi = tuple(lo), tuple(mid), tuple(hi)
            np.add(a[lo], a[hi], out=t[mid])
            t[mid] *= 0.25
            a[mid] *= 0.5
            a[mid] += t[mid]
    return a


def _erfinv(x):
    a = 0.147
    x = np.clip(x, -0.99995, 0.99995)
    ln = np.log(1.0 - x * x)
    t = 2.0 / (math.pi * a) + 0.5 * ln
    return np.sign(x) * np.sqrt(np.sqrt(t * t - ln / a) - t)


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
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float((a * np.cross(b, c)).sum() / 6.0)


def _vote(vox, lab, n_lab):
    key = vox.astype(np.int64) * n_lab + lab
    u, c = np.unique(key, return_counts=True)
    v, l = u // n_lab, u % n_lab
    o = np.lexsort((c, v))
    v, l = v[o], l[o]
    last = np.r_[v[1:] != v[:-1], True]
    return v[last], l[last]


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


def model_grid(V, T, voxel, band, pad=4):
    lo = V.min(0) - (pad + band) * voxel
    dims = np.ceil((V.max(0) - lo) / voxel).astype(int) + pad + int(band) + 1
    Vg = np.ascontiguousarray((V - lo) / voxel, dtype=np.float32)
    grid = _vdb.FloatGrid.createLevelSetFromPolygons(
        Vg, triangles=np.ascontiguousarray(T, dtype=np.uint32),
        transform=_vdb.createLinearTransform(voxelSize=1.0), halfWidth=float(band))
    phi = np.empty(tuple(int(x) for x in dims), dtype=np.float32)
    grid.copyToArray(phi, ijk=(0, 0, 0))
    return phi, lo


def surface_samples(Vg, T, L, step=0.7, most=48):
    a, b, c = Vg[T[:, 0]], Vg[T[:, 1]], Vg[T[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    n[ok] /= ln[ok, None]
    longest = np.sqrt(np.maximum(np.maximum(((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1)),
                                 ((a - c) ** 2).sum(1)))
    m = np.clip(np.ceil(longest / step), 1, most).astype(int)
    m[~ok] = 0
    P, N, Lb = [], [], []
    for k in np.unique(m):
        if k == 0:
            continue
        s = np.flatnonzero(m == k)
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        low = (i + j) < k
        up = (i + j) < k - 1
        uu = np.r_[(i[low] + 1 / 3.0), (i[up] + 2 / 3.0)] / k
        vv = np.r_[(j[low] + 1 / 3.0), (j[up] + 2 / 3.0)] / k
        for x0 in range(0, len(s), 200000):
            ss = s[x0:x0 + 200000]
            p = (a[ss, None, :] * (1 - uu - vv)[None, :, None] + b[ss, None, :] * uu[None, :, None]
                 + c[ss, None, :] * vv[None, :, None])
            P.append(p.reshape(-1, 3).astype(np.float32))
            N.append(np.repeat(n[ss], len(uu), 0).astype(np.float32))
            Lb.append(np.repeat(L[ss], len(uu)))
    return np.concatenate(P), np.concatenate(N), np.concatenate(Lb)


def rind(phi, dom, P, N, Lb, n_lab, depth):
    shape = phi.shape
    ny, nz = shape[1], shape[2]
    lab = np.full(shape, -1, dtype=np.int16)
    Lf, Df, Ff = lab.ravel(), dom.ravel(), phi.ravel()
    alive = np.ones(len(P), dtype=bool)
    hi = np.array(shape) - 1
    t = 0.0
    while t <= depth + 1e-6 and alive.any():
        Q = np.rint(P[alive] - N[alive] * t).astype(np.int64)
        inside = ((Q >= 0) & (Q <= hi)).all(1)
        vox = (Q[:, 0] * ny + Q[:, 1]) * nz + Q[:, 2]
        vox[~inside] = 0
        good = inside & Df[vox]
        if t > 0:
            good &= Ff[vox] < -0.45 * t
        idx = np.flatnonzero(alive)
        alive[idx[~good]] = False
        v, l = _vote(vox[good], Lb[idx[good]], n_lab)
        free = Lf[v] < 0
        Lf[v[free]] = l[free]
        t += 1.0
    return lab


def fill(lab, dom, rounds=None):
    shape = lab.shape
    ny, nz = shape[1], shape[2]
    Lf, Df = lab.ravel(), dom.ravel()
    offs = (1, -1, nz, -nz, ny * nz, -ny * nz)
    front = np.flatnonzero(Lf >= 0)
    size = Lf.size
    done = 0
    while len(front) and (rounds is None or done < rounds):
        nxt = []
        for o in offs:
            nb = front + o
            ok = (nb >= 0) & (nb < size)
            nb, src = nb[ok], front[ok]
            m = Df[nb] & (Lf[nb] < 0)
            nb, src = nb[m], src[m]
            Lf[nb] = Lf[src]
            nxt.append(nb)
        front = np.unique(np.concatenate(nxt))
        done += 1
    return lab


OUT_REACH = 20


def colours_outside(lab, dom, reach=OUT_REACH):
    out = lab.copy()
    fill(out, ~dom, reach)
    out[dom] = -1
    return out


def _boxes(lab, n_lab):
    lo = np.full((n_lab, 3), 1 << 30, dtype=np.int64)
    hi = np.full((n_lab, 3), -1, dtype=np.int64)
    for ax in range(3):
        for i in range(lab.shape[ax]):
            sl = [slice(None)] * 3
            sl[ax] = i
            u = np.unique(lab[tuple(sl)])
            u = u[u >= 0]
            lo[u, ax] = np.minimum(lo[u, ax], i)
            hi[u, ax] = np.maximum(hi[u, ax], i)
    return lo, hi


def soap(lab, fixed, n_lab, rounds, passes=3, say=None):
    shape = np.array(lab.shape)
    lo, hi = _boxes(lab, n_lab)
    grow = passes + 1
    for it in range(rounds):
        best = np.zeros(lab.shape, dtype=np.float32)
        new = lab.copy()
        for k in range(n_lab):
            if hi[k, 0] < lo[k, 0]:
                continue
            a = np.maximum(lo[k] - grow * (it + 1), 0)
            b = np.minimum(hi[k] + grow * (it + 1) + 1, shape)
            sl = tuple(slice(int(a[i]), int(b[i])) for i in range(3))
            ind = (lab[sl] == k).astype(np.float32)
            _blur(ind, passes)
            m = ind > best[sl]
            best[sl][m] = ind[m]
            new[sl][m] = k
        keep = fixed | (lab < 0)
        new[keep] = lab[keep]
        changed = int((new != lab).sum())
        lab[...] = new
        if say:
            say(it, changed)
        if changed == 0:
            break
    return lab


LEVELS = ((8, 30, 6), (4, 14, 6), (2, 6, 5), (1, 2, 3))


def _pool(a, s, fn):
    pad = [(0, (-n) % s) for n in a.shape]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    n = [x // s for x in a.shape]
    a = a.reshape(n[0], s, n[1], s, n[2], s)
    return fn(fn(fn(a, axis=5), axis=3), axis=1)


def settle(lab, fixed, n_lab, levels=LEVELS, tidy=1, say=None, ext=None):
    free = (~fixed) & (lab >= 0)
    if ext is not None:
        work = np.where(lab >= 0, lab, ext)
        hold = fixed | ((lab < 0) & (ext >= 0))
    else:
        work, hold = lab, fixed
    big = np.iinfo(lab.dtype).max
    for stride, rounds, passes in levels:
        if stride == 1:
            soap(work, hold, n_lab, rounds, passes, say=say)
            continue
        o = stride // 2
        sub = np.ascontiguousarray(work[o::stride, o::stride, o::stride])
        if min(sub.shape) < 8:
            continue
        top = _pool(np.where(hold, work, -1), stride, np.max)
        low = _pool(np.where(hold, work, big), stride, np.min)
        top = top[:sub.shape[0], :sub.shape[1], :sub.shape[2]]
        low = low[:sub.shape[0], :sub.shape[1], :sub.shape[2]]
        fsub = (top >= 0) & (top == low) & (sub >= 0)
        sub[fsub] = top[fsub]
        del top, low
        soap(sub, fsub, n_lab, rounds, passes, say=say)
        up = sub
        for ax in range(3):
            up = np.repeat(up, stride, axis=ax)
        pad = [(0, max(0, lab.shape[i] - up.shape[i])) for i in range(3)]
        if any(p[1] for p in pad):
            up = np.pad(up, pad, mode="edge")
        up = up[:lab.shape[0], :lab.shape[1], :lab.shape[2]]
        m = free & (up >= 0)
        work[m] = up[m]
    if work is not lab:
        lab[free] = work[free]
    if tidy:
        soap(lab, np.zeros_like(fixed), n_lab, tidy, BLUR, say=say)
    return lab


def contacts(lab, n_lab):
    out = {}
    for ax in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        A, B = lab[tuple(lo)], lab[tuple(hi)]
        m = (A != B) & (A >= 0) & (B >= 0)
        a, b = A[m].astype(np.int64), B[m].astype(np.int64)
        key = np.minimum(a, b) * n_lab + np.maximum(a, b)
        u, c = np.unique(key, return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            p = (k // n_lab, k % n_lab)
            out[p] = out.get(p, 0) + n
    return out


def _spread(a, passes):
    a = a.copy()
    for _ in range(passes):
        b = a.copy()
        for ax in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[ax], hi[ax] = slice(0, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            a[lo] |= b[hi]
            a[hi] |= b[lo]
    return a


def drop_films(lab, dom, n_lab, r):
    if r < 1:
        return 0
    lo, hi = _boxes(lab, n_lab)
    shape = np.array(lab.shape)
    gone = np.zeros(lab.shape, dtype=bool)
    for k in range(n_lab):
        if hi[k, 0] < lo[k, 0]:
            continue
        a = np.maximum(lo[k] - r - 1, 0)
        b = np.minimum(hi[k] + r + 2, shape)
        sl = tuple(slice(int(a[i]), int(b[i])) for i in range(3))
        own = lab[sl] == k
        other = (lab[sl] >= 0) & ~own
        core = own & ~_spread(other, r)
        gone[sl] |= own & ~_spread(core, r)
    n = int(gone.sum())
    if n:
        lab[gone] = -1
        fill(lab, dom)
    return n


def faces_between(lab, n_lab):
    keys, cen, nrm = [], [], []
    for ax in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        A, B = lab[tuple(lo)], lab[tuple(hi)]
        m = (A != B) & (A >= 0) & (B >= 0)
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        a, b = A.ravel()[idx].astype(np.int64), B.ravel()[idx].astype(np.int64)
        c = np.stack(np.unravel_index(idx, A.shape), 1).astype(np.float32)
        c[:, ax] += 0.5
        d = np.zeros((len(idx), 3), dtype=np.float32)
        d[:, ax] = np.where(a < b, 1.0, -1.0)
        keys.append(np.minimum(a, b) * n_lab + np.maximum(a, b))
        cen.append(c)
        nrm.append(d)
    if not keys:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.concatenate(keys), np.concatenate(cen), np.concatenate(nrm)


def _frame(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _patches(X):
    q = np.rint(X * 2).astype(np.int64)
    q -= q.min(0)
    span = q.max(0) + 5
    flat = (q[:, 0] * span[1] + q[:, 1]) * span[2] + q[:, 2]
    o = np.argsort(flat)
    fs = flat[o]
    A, B = [], []
    rng = (-2, -1, 0, 1, 2)
    for dx in rng:
        for dy in rng:
            for dz in rng:
                off = (dx * span[1] + dy) * span[2] + dz
                if off <= 0 or abs(dx) + abs(dy) + abs(dz) > 3:
                    continue
                j = np.searchsorted(fs, fs + off)
                ok = (j < len(fs))
                ok[ok] &= fs[j[ok]] == (fs + off)[ok]
                A.append(o[np.flatnonzero(ok)])
                B.append(o[j[ok]])
    if not A:
        return np.arange(len(X))
    return _components(len(X), np.concatenate(A), np.concatenate(B))


def _biggest_circle(P2, cell=1.5):
    lo = P2.min(0) - 2 * cell
    ij = np.floor((P2 - lo) / cell).astype(np.int64)
    w, hgt = ij.max(0) + 3
    img = np.zeros((w, hgt), dtype=bool)
    img[ij[:, 0], ij[:, 1]] = True
    big = img.copy()
    big[1:] |= img[:-1]; big[:-1] |= img[1:]; big[:, 1:] |= img[:, :-1]; big[:, :-1] |= img[:, 1:]
    sm = big.copy()
    sm[1:] &= big[:-1]; sm[:-1] &= big[1:]; sm[:, 1:] &= big[:, :-1]; sm[:, :-1] &= big[:, 1:]
    img |= sm
    cur, last, n = img, img, 0.0
    while cur.any():
        last = cur
        nx = cur.copy()
        nx[1:] &= cur[:-1]; nx[:-1] &= cur[1:]; nx[:, 1:] &= cur[:, :-1]; nx[:, :-1] &= cur[:, 1:]
        nx[0] = nx[-1] = False
        nx[:, 0] = nx[:, -1] = False
        if n % 2 >= 1:
            d = nx.copy()
            d[1:, 1:] &= cur[:-1, :-1]; d[:-1, :-1] &= cur[1:, 1:]
            d[1:, :-1] &= cur[:-1, 1:]; d[:-1, 1:] &= cur[1:, :-1]
            nx = d
            n += 0.41
        n += 1.0
        cur = nx
    idx = np.argwhere(last)
    c = idx[len(idx) // 2] if len(idx) else np.array([w // 2, hgt // 2])
    c = idx[np.argmin(((idx - idx.mean(0)) ** 2).sum(1))] if len(idx) else c
    return lo + (c + 0.5) * cell, max(n - 0.5, 0.0) * cell


def flat_pairs(keys, cen, relief):
    out = {}
    if not len(keys):
        return out
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    cuts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[cuts[1:], len(ks)]
    for s0, s1 in zip(cuts.tolist(), ends.tolist()):
        sel = order[s0:s1]
        if len(sel) < max(30.0 * relief * relief, 12.0):
            out[int(ks[s0])] = False
            continue
        X = cen[sel[::max(len(sel) // 20000, 1)]].astype(np.float64)
        X = X - X.mean(0)
        w, v = np.linalg.eigh(X.T @ X)
        dev = np.abs(X @ v[:, 0])
        out[int(ks[s0])] = bool(np.percentile(dev, 97) <= max(1.5, 0.03 * math.sqrt(len(sel))))
    return out


def plan_connectors(lab, phi, count, n_lab, o, h, faces=None):
    kind = o["connector"]
    cl = o["clearance"] / h
    wall = o["wall"] / h
    keys, cen, nrm = faces if faces is not None else faces_between(lab, n_lab)
    specs, seams = [], []
    if not len(keys):
        return specs, seams
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    cuts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[cuts[1:], len(ks)]
    hi = np.array(lab.shape) - 1

    def label_at(P):
        q = np.clip(np.rint(P).astype(np.int64), 0, hi)
        return lab[q[:, 0], q[:, 1], q[:, 2]], phi[q[:, 0], q[:, 1], q[:, 2]]

    for s0, s1 in zip(cuts.tolist(), ends.tolist()):
        sel = order[s0:s1]
        a, b = int(ks[s0] // n_lab), int(ks[s0] % n_lab)
        seam = dict(a=a, b=b, connector="NONE", skipped="", area=float(len(sel)) * h * h)
        seams.append(seam)
        if kind == "NONE":
            continue
        need = {"MAGNET": o["magnet_r"] / h, "BALL": max(o["peg_min_r"], o["ball_min_r"]) / h}.get(
            kind, o["peg_min_r"] / h)
        if len(sel) < 3.0 * need * need:
            seam["skipped"] = "too small"
            continue
        X, D = cen[sel].astype(np.float64), nrm[sel].astype(np.float64)
        comp = _patches(X)
        u, cnt = np.unique(comp, return_counts=True)
        m = comp == u[np.argmax(cnt)]
        X, D = X[m], D[m]
        n0 = D.sum(0)
        ln = float(np.linalg.norm(n0))
        if ln < 1e-9:
            seam["skipped"] = "not flat"
            continue
        n0 /= ln
        e1, e2 = _frame(n0)
        mid = X.mean(0)
        P2 = np.stack([(X - mid) @ e1, (X - mid) @ e2], 1)
        c2, r_in = _biggest_circle(P2)
        d2 = ((P2 - c2) ** 2).sum(1)
        near = d2 < max(2.0, 0.25 * r_in) ** 2
        if not near.any():
            seam["skipped"] = "too small"
            continue
        c3 = X[near].mean(0)
        loc = d2 < (0.95 * r_in) ** 2
        n = D[loc].sum(0)
        n /= max(float(np.linalg.norm(n)), 1e-9)
        e1, e2 = _frame(n)
        if kind == "BALL":
            r = min(r_in * o["peg_fill"], o["peg_max_r"] / h, r_in - cl - wall)
            small = r < max(o["peg_min_r"], o["ball_min_r"]) / h
        elif kind == "MAGNET":
            r = o["magnet_r"] / h
            small = r > r_in - 2 * cl - wall
        else:
            r = min(r_in * o["peg_fill"], o["peg_max_r"] / h, r_in - 2 * cl - wall)
            small = r < o["peg_min_r"] / h
        seam["r_in"] = r_in * h
        if small:
            seam["skipped"] = "too small"
            continue
        def attempt(r):
            if r < 2.0:
                return None, "too fine for the grid"
            foot = d2 < (r + 2 * cl + 0.5 * wall) ** 2
            dev = np.abs((X[foot] - c3) @ n)
            dev = float(np.percentile(dev, 97)) if len(dev) else 0.0
            seam["dev"] = dev * h
            if dev > max(1.5, 0.6 * r):
                return None, "not flat"
            ang = np.linspace(0, 2 * np.pi, 10, endpoint=False)
            ring = (r + cl + wall) * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)

            def room(lbl, direction, most):
                t, got = dev + 2.0, 0.0
                while True:
                    P = c3 + direction * t + np.r_[np.zeros((1, 3)), ring]
                    l, f = label_at(P)
                    if (l != lbl).any() or (f > -0.5 * wall).any():
                        return got - wall
                    got = t
                    if t >= most + wall:
                        return most
                    t = min(t + 1.0, most + wall)

            a_small = (count[a] <= count[b]) == (o.get("peg_on", "small") != "big")
            spec = dict(kind=kind, c=c3, e1=e1, e2=e2, r=r, cl=cl, segs=int(o["segs"]),
                        chamfer=0.12 * r, back=dev + 2.5)
            if kind == "MAGNET":
                dep = o["magnet_h"] / h
                if min(room(a, -n, dep + cl), room(b, n, dep + cl)) < dep + cl:
                    return None, "too thin"
                spec.update(a=a, b=b, n=n, depth=dep + cl, segs=32)
            elif kind == "DOWEL":
                want = r * o["peg_len"]
                da = min(want, room(a, -n, want))
                db = min(want, room(b, n, want))
                if min(da, db) < max(0.6 * r, 0.8 / h):
                    return None, "too thin"
                spec.update(a=a, b=b, n=n, depth_a=da + cl, depth_b=db + cl)
                spec["pin"] = dict(below=da - cl, length=da + db - 2 * cl)
            elif kind == "BALL":
                rb = r
                rc = rb + cl
                ro = min(rb * (1.0 - o["ball_snap"]), rc * 0.999)
                zc = min(math.sqrt(max(rc * rc - ro * ro, 0.0)), rb * 0.95)
                done = False
                for on_a in ((True, False) if a_small else (False, True)):
                    sock, d = (b, n) if on_a else (a, -n)
                    if room(sock, d, zc + rc) < zc + rc:
                        continue
                    spec.update(a=a if on_a else b, b=sock, n=d, rb=rb, rc=rc, zc=zc,
                                rn=math.sqrt(max(rb * rb - zc * zc, 0.0)),
                                ro=math.sqrt(max(rc * rc - zc * zc, 0.0)), depth=zc + rc)
                    done = True
                    break
                if not done:
                    return None, "too thin"
            else:
                want = 2 * r * o["peg_len"]
                done = False
                for on_a in ((True, False) if a_small else (False, True)):
                    sock, d = (b, n) if on_a else (a, -n)
                    dep = min(want, room(sock, d, want + cl))
                    if dep >= max(0.8 * r, 1.0 / h) + dev:
                        spec.update(a=a if on_a else b, b=sock, n=d, depth=dep)
                        done = True
                        break
                if not done:
                    return None, "too thin"
            return spec, ""

        r_min = (max(o["peg_min_r"], o["ball_min_r"]) if kind == "BALL" else o["peg_min_r"]) / h
        tries = [r] if kind == "MAGNET" else [x for x in (r, 0.7 * r, 0.5 * r) if x >= r_min] or [r]
        spec = None
        for r in tries:
            spec, why_not = attempt(r)
            if spec is not None:
                break
        if spec is None:
            seam["skipped"] = why_not
            continue
        seam["connector"] = kind
        seam["radius"] = r * h
        spec["seam"] = len(seams) - 1
        specs.append(spec)
    if kind != "MAGNET" and len(specs) > 1:
        boss = list(range(n_lab))

        def find(x):
            while boss[x] != x:
                boss[x] = boss[boss[x]]
                x = boss[x]
            return x

        keep = []
        for sp in sorted(specs, key=lambda sp: -seams[sp["seam"]]["area"]):
            ra, rb = find(sp["a"]), find(sp["b"])
            if ra == rb:
                seams[sp["seam"]].update(connector="NONE", skipped="not needed")
                continue
            boss[ra] = rb
            keep.append(sp)
        specs = sorted(keep, key=lambda sp: sp["seam"])
    return specs, seams


def _conn_box(spec, extra=4.0):
    reach = max(spec.get("depth", 0.0), spec.get("depth_a", 0.0), spec.get("depth_b", 0.0))
    reach = max(reach, spec["back"] + 2.0)
    rad = math.sqrt((spec.get("rc", spec["r"]) + 2 * spec["cl"]) ** 2 + reach ** 2) + extra
    return np.floor(spec["c"] - rad).astype(np.int64), np.ceil(spec["c"] + rad).astype(np.int64) + 1


def _conn_coords(spec, a, b, flip=False):
    n = -spec["n"] if flip else spec["n"]
    ax = [np.arange(a[i], b[i], dtype=np.float32) - np.float32(spec["c"][i]) for i in range(3)]
    X = ax[0][:, None, None]
    Y = ax[1][None, :, None]
    Z = ax[2][None, None, :]
    t = X * np.float32(n[0]) + Y * np.float32(n[1]) + Z * np.float32(n[2])
    segs = spec["segs"]
    if segs >= 16 or spec["kind"] in ("BALL", "MAGNET"):
        rho = np.sqrt(np.maximum(X * X + Y * Y + Z * Z - t * t, 0.0))
    else:
        u = X * np.float32(spec["e1"][0]) + Y * np.float32(spec["e1"][1]) + Z * np.float32(spec["e1"][2])
        v = X * np.float32(spec["e2"][0]) + Y * np.float32(spec["e2"][1]) + Z * np.float32(spec["e2"][2])
        rho = np.full(t.shape, -1e9, dtype=np.float32)
        for k in range(segs):
            th = 2 * math.pi * (k + 0.5) / segs
            np.maximum(rho, u * np.float32(math.cos(th)) + v * np.float32(math.sin(th)), out=rho)
        rho = rho / np.float32(math.cos(math.pi / segs))
    return t, rho


def apply_connectors(f, ph, origin, k, specs, gap, relief):
    touched = []
    hi_all = origin + np.array(f.shape)
    for sp in specs:
        if k not in (sp["a"], sp["b"]):
            continue
        back = sp["back"] + gap
        lo, hi = _conn_box(sp)
        a, b = np.maximum(lo, origin), np.minimum(hi, hi_all)
        if (b <= a).any():
            continue
        sl = tuple(slice(int(a[i] - origin[i]), int(b[i] - origin[i])) for i in range(3))
        kind = sp["kind"]
        on_a = k == sp["a"]
        r, cl = sp["r"], sp["cl"]
        if kind in ("MAGNET", "DOWEL"):
            t, rho = _conn_coords(sp, a, b, flip=on_a)
            dep = sp["depth"] if kind == "MAGNET" else (sp["depth_a"] if on_a else sp["depth_b"])
            flare = np.clip(min(relief, 0.9 * cl) - (t - gap), 0.0, None)
            hole = np.maximum(np.maximum(rho - (r + cl) - flare, t - dep), -(t + back))
            f[sl] = np.maximum(f[sl], -hole)
            touched.append((a, b, False))
        elif kind == "BALL":
            t, rho = _conn_coords(sp, a, b)
            d2 = rho * rho + (t - sp["zc"]) ** 2
            if on_a:
                ball = np.sqrt(d2) - sp["rb"]
                neck = np.maximum(np.maximum(rho - sp["rn"], t - sp["zc"]), -(t + back))
                add = np.maximum(np.minimum(ball, neck), ph[sl])
                f[sl] = np.minimum(f[sl], add)
            else:
                room_ = np.sqrt(d2) - sp["rc"]
                mouth = np.maximum(np.maximum(rho - sp["ro"], t - sp["zc"]), -(t + back))
                f[sl] = np.maximum(f[sl], -np.minimum(room_, mouth))
            touched.append((a, b, on_a))
        else:
            t, rho = _conn_coords(sp, a, b)
            if on_a:
                dep, ch = sp["depth"], sp["chamfer"]
                peg = np.maximum(np.maximum(rho - r, t - dep), -(t + back))
                peg = np.maximum(peg, (rho - r + t - dep + ch) * 0.70710678)
                f[sl] = np.minimum(f[sl], np.maximum(peg, ph[sl]))
            else:
                dep = sp["depth"] + cl
                flare = np.clip(min(relief, 0.9 * cl) - (t - gap), 0.0, None)
                hole = np.maximum(np.maximum(rho - (r + cl) - flare, t - dep), -(t + back))
                f[sl] = np.maximum(f[sl], -hole)
            touched.append((a, b, on_a))
    return touched


def part_field(lab_c, dom_c, k):
    ind = (lab_c == k).astype(np.float32)
    _blur(ind)
    den = dom_c.astype(np.float32)
    _blur(den)
    u = np.where(den > 0.02, ind / np.maximum(den, 0.02), 0.0)
    return (-SIGMA * math.sqrt(2.0)) * _erfinv(2.0 * u - 1.0)


WIDE = 4
WIDE_BLUR = 4
WIDE_SIGMA = math.sqrt(WIDE_BLUR / 2.0 * WIDE * WIDE + WIDE * WIDE / 12.0)
WIDE_MOVE = 1.25
WIDE_FROM, WIDE_FULL = 2.5, 8.5


def _shrink(a, s):
    x, y, z = (n // s for n in a.shape)
    return a.reshape(x, s, y, s, z, s).mean(axis=(1, 3, 5), dtype=np.float32)


class WideField:

    def __init__(self, lab, dom, n_lab):
        s = WIDE
        self.lab, self.n_lab = lab, n_lab
        self.shape = tuple(-(-n // s) for n in lab.shape)
        pad = [(0, c * s - n) for c, n in zip(self.shape, lab.shape)]
        den = _shrink(np.pad(dom, pad).astype(np.float32), s)
        self.den = np.maximum(_blur(den, WIDE_BLUR), 0.01)
        self.lo, self.hi = _boxes(lab, n_lab)
        self.best = np.zeros(self.shape, dtype=np.float32)
        self.who = np.full(self.shape, -1, dtype=np.int32)
        self.second = np.zeros(self.shape, dtype=np.float32)
        for k in range(n_lab):
            got = self.share(k)
            if got is None:
                continue
            sl, u = got
            b, w, c2 = self.best[sl], self.who[sl], self.second[sl]
            top = u > b
            c2[...] = np.where(top, b, np.maximum(c2, u))
            w[top] = k
            b[top] = u[top]

    def share(self, k):
        s = WIDE
        if self.hi[k, 0] < self.lo[k, 0]:
            return None
        q = WIDE_BLUR + 1
        a = self.lo[k] // s
        b = -(-(self.hi[k] + 1) // s)
        fa, fb = a * s, b * s
        ind = self.lab[tuple(slice(int(fa[i]), int(min(fb[i], self.lab.shape[i]))) for i in range(3))] == k
        ind = np.pad(ind, [(0, int(fb[i] - fa[i]) - ind.shape[i]) for i in range(3)])
        ind = _shrink(ind.astype(np.float32), s)
        A = np.maximum(a - q, 0)
        B = np.minimum(b + q, np.array(self.shape))
        ind = np.pad(ind, [(int(a[i] - A[i]) + 1, int(B[i] - b[i]) + 1) for i in range(3)])
        _blur(ind, WIDE_BLUR)
        ind = ind[1:-1, 1:-1, 1:-1]
        sl = tuple(slice(int(A[i]), int(B[i])) for i in range(3))
        return sl, ind / self.den[sl]

    def field(self, k, origin, shape):
        s = WIDE
        got = self.share(k)
        if got is None:
            return np.full(shape, 4.0, dtype=np.float32)
        sl, u = got
        other = np.where(self.who[sl] == k, self.second[sl], self.best[sl])
        psi = (-WIDE_SIGMA * math.sqrt(2.0)) * _erfinv(u - other)
        out = psi
        for ax in range(3):
            x = (np.arange(origin[ax], origin[ax] + shape[ax]) - (s - 1) / 2.0) / s - sl[ax].start
            x = np.clip(x, 0.0, max(out.shape[ax] - 1.0, 0.0))
            i0 = np.minimum(x.astype(np.int64), max(out.shape[ax] - 2, 0))
            t = (x - i0).astype(np.float32)
            sh = [1, 1, 1]
            sh[ax] = shape[ax]
            lo_ = np.take(out, i0, axis=ax)
            hi_ = np.take(out, np.minimum(i0 + 1, out.shape[ax] - 1), axis=ax)
            out = lo_ + (hi_ - lo_) * t.reshape(sh)
        return np.clip(out, -4.0, 4.0)


def _true_up(psi):
    g2 = np.zeros(psi.shape, dtype=np.float32)
    for ax in range(3):
        if psi.shape[ax] < 3:
            continue
        lo = [slice(None)] * 3
        mid = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], mid[ax], hi[ax] = slice(0, -2), slice(1, -1), slice(2, None)
        d = (psi[tuple(hi)] - psi[tuple(lo)]) * np.float32(0.5)
        d *= d
        g2[tuple(mid)] += d
    np.sqrt(g2, out=g2)
    np.clip(g2, 0.4, 2.5, out=g2)
    psi /= g2
    return psi


def _deepen(psi, own, near, reach):
    shape = psi.shape
    ny, nz = shape[1], shape[2]
    Pf = psi.ravel()
    todo = (own & near & (psi < -1.6)).ravel()
    front = np.flatnonzero((own & (psi >= -1.6) & (psi < -0.6)).ravel())
    Pf[todo] = -1e3
    offs = (1, -1, nz, -nz, ny * nz, -ny * nz)
    size = Pf.size
    for _ in range(int(math.ceil(reach)) + 1):
        if not len(front):
            break
        nxt = []
        for o in offs:
            nb = front + o
            ok = (nb >= 0) & (nb < size)
            nb, src = nb[ok], front[ok]
            m = todo[nb]
            nb, src = nb[m], src[m]
            Pf[nb] = Pf[src] - 1.0
            todo[nb] = False
            nxt.append(nb)
        front = np.unique(np.concatenate(nxt))
    Pf[Pf < -(reach + 2.0)] = -(reach + 2.0)
    return psi


def mesh_field(f, origin, band):
    g = _vdb.FloatGrid(float(band))
    g.copyFromArray(np.ascontiguousarray(f, dtype=np.float32),
                    ijk=tuple(int(x) for x in origin))
    pts, tris, quads = g.convertToPolygons(isovalue=0.0, adaptivity=0.0)
    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if len(quads):
        d02 = ((pts[quads[:, 0]] - pts[quads[:, 2]]) ** 2).sum(1)
        d13 = ((pts[quads[:, 1]] - pts[quads[:, 3]]) ** 2).sum(1)
        s = d02 <= d13
        q1 = np.where(s[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
        q2 = np.where(s[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])
        tris = np.concatenate([tris, q1, q2])
    if len(tris) and signed_volume(pts, tris) < 0:
        tris = tris[:, ::-1].copy()
    return pts, tris


def _sample(grid, pts):
    hi = np.array(grid.shape) - 1
    p = np.clip(pts, 0.0, hi - 1e-6)
    i0 = np.minimum(p.astype(np.int64), hi - 1)
    t = (p - i0).astype(np.float32)
    out = np.zeros(len(p), dtype=np.float32)
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1.0 - t[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1.0 - t[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1.0 - t[:, 2]
                out += wx * wy * wz * grid[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
    return out


def split_solid(V, T, L, opts=None, progress=None):
    o = dict(DEFAULTS)
    o.update(opts or {})
    say = progress or (lambda f, t: None)
    V = np.asarray(V, dtype=np.float64)
    T = np.asarray(T, dtype=np.int64)
    L = np.asarray(L, dtype=np.int64)
    warnings = []

    V, T, kept = weld(V, T)
    L = L[kept]
    V, T, L, holes, n_open = close_holes(V, T, L)
    if holes:
        warnings.append("The model had %d hole%s (%d open edges); %s closed for the cut."
                        % (holes, "" if holes == 1 else "s", n_open,
                           "it was" if holes == 1 else "they were"))

    ids, Lc = np.unique(L, return_inverse=True)
    Lc = Lc.reshape(-1)
    n_lab = len(ids)
    if signed_volume(V, T) < 0:
        T = T[:, ::-1].copy()

    size = float((V.max(0) - V.min(0)).max())
    h = float(o["voxel"]) or max(size / float(o["grid"]), float(o["voxel_min"]))
    ext = (V.max(0) - V.min(0)) / h + 12
    while float(np.prod(ext)) > float(o["max_cells"]):
        h *= 1.1
        ext = (V.max(0) - V.min(0)) / h + 12
    depth = max(2.0, float(o["plate"]) / h)
    gap = 0.5 * float(o["fit_gap"]) / h
    relief = min(float(o["relief"]) / h, 12.0)
    band = float(min(max(WIDE_FULL + 1.5, depth + 1.5, relief + 3.0), 16.0))

    say(0.02, "Making the solid")
    phi, lo = model_grid(V, T, h, band)
    Vg = (V - lo) / h
    dom = phi < 0.75
    if int((phi < -1.0).sum()) < 50:
        warnings.append("The model has no inside to cut: it is an open or paper-thin skin. "
                        "Run Tools > Prep New Model (it closes holes), or use Cut Style: "
                        "Keep the Mesh.")
        return dict(parts=[], pins=[], seams=[], warnings=warnings, connectors=[],
                    fit=dict(gap=0.0, relief=0.0, faces=0, trimmed=0, skins=0),
                    grid=dict(voxel=h, shape=phi.shape, lo=lo, labels=None, ids=ids))
    say(0.12, "Giving the inside to the parts")
    P, N, Lb = surface_samples(Vg, T, Lc)
    lab = rind(phi, dom, P, N, Lb, n_lab, depth)
    del P, N, Lb
    fixed = lab >= 0
    ext = colours_outside(lab, dom)
    fill(lab, dom)
    dom &= lab >= 0
    say(0.30, "Smoothing the cuts")
    settle(lab, fixed, n_lab, ext=ext)
    del fixed, ext
    drop_films(lab, dom, n_lab, int(round(min(max(0.5 * float(o["thin"]) / h, 1.0), 3.0))))

    count = np.bincount(lab[lab >= 0].astype(np.int64), minlength=n_lab)
    least = float(o["min_volume"]) / h ** 3 or 30.0
    joined = 0
    con = contacts(lab, n_lab)
    for k in np.argsort(count):
        if count[k] == 0 or count[k] >= least:
            continue
        best = max(((n, a if b == k else b) for (a, b), n in con.items() if k in (a, b)),
                   default=None)
        if best is None:
            continue
        lab[lab == k] = best[1]
        count[best[1]] += count[k]
        count[k] = 0
        joined += 1
        con = contacts(lab, n_lab)
    if joined:
        warnings.append("%d part%s too small to print as a piece and stayed with the part "
                        "next to %s." % (joined, " was" if joined == 1 else "s were",
                                         "it" if joined == 1 else "them"))

    say(0.42, "Placing the connectors")
    count = np.bincount(lab[lab >= 0].astype(np.int64), minlength=n_lab)
    faces = faces_between(lab, n_lab)
    specs, seams = plan_connectors(lab, phi, count, n_lab, o, h, faces)
    wavy = {}
    n_flat = 0
    if relief > 0 and len(faces[0]):
        flat = flat_pairs(faces[0], faces[1], relief)
        n_flat = sum(1 for v in flat.values() if v)
        bad = np.array([kk for kk, v in flat.items() if not v], dtype=np.int64)
        m = np.isin(faces[0], bad)
        for part_col in (faces[0][m] // n_lab, faces[0][m] % n_lab):
            if not len(part_col):
                break
            order = np.argsort(part_col, kind="stable")
            pc, cc = part_col[order], faces[1][m][order]
            cuts = np.flatnonzero(np.r_[True, pc[1:] != pc[:-1]])
            for s0, s1 in zip(cuts.tolist(), np.r_[cuts[1:], len(pc)].tolist()):
                wavy.setdefault(int(pc[s0]), []).append(cc[s0:s1])
    del faces
    fine = [sp for sp in specs if sp["kind"] == "BALL" and sp["rb"] * float(o["ball_snap"]) < 0.5]
    if fine:
        warnings.append("%d ball joint%s a snap lip finer than the grid: %s may not hold. "
                        "Use Detail: Fine, a bigger Snap, or Cut Style: Keep the Mesh."
                        % (len(fine), " has" if len(fine) == 1 else "s have",
                           "it" if len(fine) == 1 else "they"))
    blo, bhi = _boxes(lab, n_lab)
    shape = np.array(lab.shape)
    for sp in specs:
        clo, chi = _conn_box(sp)
        for k in (sp["a"], sp["b"]):
            blo[k] = np.minimum(blo[k], clo)
            bhi[k] = np.maximum(bhi[k], chi)
    parts = []
    pad = 4
    wide = WideField(lab, dom, n_lab) if o["wide"] else None
    todo = [k for k in range(n_lab) if count[k] > 0]
    for num, k in enumerate(todo):
        say(0.45 + 0.5 * num / max(len(todo), 1), "Making piece %d of %d" % (num + 1, len(todo)))
        a = np.maximum(blo[k] - pad, 0)
        b = np.minimum(bhi[k] + pad + 1, shape)
        sl = tuple(slice(int(a[i]), int(b[i])) for i in range(3))
        psi = part_field(lab[sl], dom[sl], k)
        ph = phi[sl]
        if o["wide"]:
            w = np.clip((-ph - WIDE_FROM) / (WIDE_FULL - WIDE_FROM), 0.0, 1.0)
            w *= w * (3.0 - 2.0 * w)
            d = wide.field(k, a, ph.shape)
            d -= psi
            np.tanh(d / WIDE_MOVE, out=d)
            d *= WIDE_MOVE
            d *= w
            psi += d
            del w, d
        _true_up(psi)
        if relief > 0:
            if relief + gap > 1.5:
                _deepen(psi, lab[sl] == k, ph > -(relief + 2.5), relief + gap + 1.0)
            f = np.maximum(np.maximum(ph, psi + gap), (ph + psi + gap + relief) * 0.70710678)
            if k in wavy:
                q = np.rint(np.concatenate(wavy[k]) - a).astype(np.int64)
                q = q[((q >= 0) & (q < np.array(ph.shape))).all(1)]
                near = np.zeros(ph.shape, dtype=bool)
                near[q[:, 0], q[:, 1], q[:, 2]] = True
                near = _spread(near, int(math.ceil(relief + gap)) + 2)
                f[near] = np.maximum(ph, psi + gap)[near]
                del near
        else:
            f = np.maximum(ph, psi + gap)
        apply_connectors(f, ph, a, k, specs, gap, relief)
        stands = [(sp["c"] * h + lo, sp["n"]) for sp in specs
                  if sp["a"] == k and sp["kind"] in ("PEG", "BALL")]
        np.clip(f, -band, band, out=f)
        pts, tris = mesh_field(f, a, band)
        if not len(tris):
            continue
        mid_t = pts[tris].mean(1)
        cut = _sample(ph, mid_t - a) < -0.6
        plug = np.zeros(len(tris), dtype=bool)
        for sp in specs:
            if k not in (sp["a"], sp["b"]):
                continue
            d = mid_t - sp["c"]
            t = d @ sp["n"]
            rho = np.linalg.norm(d - np.outer(t, sp["n"]), axis=1)
            wide_r = (sp["rc"] if sp["kind"] == "BALL" else sp["r"] + sp["cl"]) + 1.5
            long_ = max(sp.get("depth", 0.0), sp.get("depth_a", 0.0), sp.get("depth_b", 0.0)) + sp["cl"] + 2.0
            m = (rho < wide_r) & (np.abs(t) > 1.0 + gap) & (np.abs(t) < long_)
            plug |= m
        cut |= plug
        del psi, f
        comp = _components(len(pts), np.r_[tris[:, 0], tris[:, 1]], np.r_[tris[:, 1], tris[:, 2]])
        tc = comp[tris[:, 0]]
        bodies = []
        for c in np.unique(tc):
            m = tc == c
            bodies.append((abs(signed_volume(pts, tris[m])), m))
        whole = sum(v for v, _ in bodies) or 1.0
        for vol, m in sorted(bodies, key=lambda x: -x[0]):
            if vol < float(o["crumb"]) * whole:
                continue
            tt = tris[m]
            used, inv = np.unique(tt, return_inverse=True)
            verts = pts[used] * h + lo
            tt = inv.reshape(-1, 3)
            parts.append(dict(verts=verts, tris=tt, label=int(ids[k]), volume=vol * h ** 3,
                              cut=cut[m], plug=plug[m],
                              skin=np.zeros(len(tt), dtype=bool),
                              orig=np.full(len(tt), -1, dtype=np.int64),
                              caps=_caps(verts, tt, cut[m], plug[m], stands),
                              open_edges=open_edges(tt, len(verts)), loops=[]))
    say(1.0, "Done")
    pins = []
    for sp in specs:
        if sp.get("pin"):
            pins.append(dict(center=sp["c"] * h + lo, axis=sp["n"], r=sp["r"] * h,
                             length=sp["pin"]["length"] * h, below=sp["pin"]["below"] * h,
                             segs=sp["segs"], e1=sp["e1"], e2=sp["e2"],
                             between=(int(ids[sp["a"]]), int(ids[sp["b"]]))))
        sp["world"] = sp["c"] * h + lo
    for sm in seams:
        sm["a"], sm["b"] = int(ids[sm["a"]]), int(ids[sm["b"]])
    return dict(parts=parts, pins=pins, seams=seams, warnings=warnings, connectors=specs,
                fit=dict(gap=float(o["fit_gap"]), relief=float(o["relief"]),
                         faces=len(seams) if (gap or relief) else 0,
                         trimmed=n_flat, skins=0),
                grid=dict(voxel=h, shape=[int(x) for x in shape], lo=lo, labels=lab, ids=ids))


def _caps(verts, tris, cut, plug=None, stands=()):
    idx = np.flatnonzero(cut if plug is None else (cut & ~plug))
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
    out = []
    for c in np.unique(comp):
        s = comp == c
        a = float(area[s].sum())
        v = n[s].sum(0)
        ln = float(np.linalg.norm(v))
        if a <= 0 or ln <= 0:
            continue
        out.append(dict(normal=v / ln, area=a, flat=bool(ln > 0.97 * a), peg=False,
                        centre=(mids[s] * area[s][:, None]).sum(0) / a))
    out.sort(key=lambda d: -d["area"])
    for point, direction in stands:
        best = None
        agree = [d for d in out if float(d["normal"] @ direction) >= 0.8]
        least = 0.05 * max((d["area"] for d in agree), default=0.0)
        for d in agree:
            if d["area"] < least:
                continue
            off = abs(float((point - d["centre"]) @ d["normal"]))
            if best is None or off < best[0]:
                best = (off, d)
        if best is not None:
            best[1]["peg"] = True
    return out[:12]
