import heapq

import numpy as np


class Cancelled(Exception):
    pass


def weld(V, T):
    V = np.asarray(V, dtype=np.float64)
    lo = V.min(0)
    span = float((V.max(0) - lo).max()) or 1.0
    q = np.round((V - lo) / span * (2 ** 20 - 1)).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    T2 = inv[np.asarray(T, dtype=np.int64)]
    keep = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    T2 = T2[keep]
    used = np.unique(T2)
    rm = np.full(len(first), -1, dtype=np.int64)
    rm[used] = np.arange(len(used))
    return V[first][used], rm[T2], keep


def mesh_graph(V, T):
    n_v = len(V)
    a = T.ravel()
    b = T[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * np.int64(n_v) + np.maximum(a, b)
    fid = np.repeat(np.arange(len(T)), 3)
    o = np.argsort(key, kind="stable")
    key, fid = key[o], fid[o]
    same = key[1:] == key[:-1]
    pairs = np.stack([fid[:-1][same], fid[1:][same]], 1)
    pk = key[1:][same]
    plen = np.linalg.norm(V[pk // n_v] - V[pk % n_v], axis=1)
    first = np.ones(len(key), dtype=bool)
    first[1:] = ~same
    uk = key[first]
    return np.stack([uk // n_v, uk % n_v], 1), pairs, plen


def refine(V, T, h_max, max_tris=900_000, rounds=10):
    V = np.asarray(V, dtype=np.float32)
    T = np.asarray(T, dtype=np.int64)
    parent = np.arange(len(T), dtype=np.int64)
    for _ in range(rounds):
        n = np.int64(len(V))
        a, b = T, T[:, [1, 2, 0]]
        ln = np.linalg.norm(V[a] - V[b], axis=2)
        key = np.minimum(a, b) * n + np.maximum(a, b)
        cut = ln > max(h_max, 0.5 * float(ln.max()))
        if not cut.any() or len(T) >= max_tris:
            break
        ck = np.unique(key[cut])
        pos = np.minimum(np.searchsorted(ck, key), len(ck) - 1)
        cut = ck[pos] == key
        lo, hi = ck // n, ck % n
        V = np.concatenate([V, (V[lo] + V[hi]) * 0.5])
        mid = np.where(cut, n + pos, -1)
        k = cut.sum(1)
        out_t, out_p = [T[k == 0]], [parent[k == 0]]
        m1 = np.nonzero(k == 1)[0]
        if len(m1):
            r = np.argmax(cut[m1], axis=1)
            t = np.take_along_axis(T[m1], (r[:, None] + np.arange(3)) % 3, 1)
            x = mid[m1, r]
            out_t += [np.stack([t[:, 0], x, t[:, 2]], 1), np.stack([x, t[:, 1], t[:, 2]], 1)]
            out_p += [parent[m1]] * 2
        m2 = np.nonzero(k == 2)[0]
        if len(m2):
            r = (np.argmin(cut[m2], axis=1) + 1) % 3
            t = np.take_along_axis(T[m2], (r[:, None] + np.arange(3)) % 3, 1)
            x = mid[m2, r]
            y = mid[m2, (r + 1) % 3]
            out_t += [np.stack([x, t[:, 1], y], 1), np.stack([t[:, 0], x, y], 1),
                      np.stack([t[:, 0], y, t[:, 2]], 1)]
            out_p += [parent[m2]] * 3
        m3 = np.nonzero(k == 3)[0]
        if len(m3):
            t = T[m3]
            x, y, z = mid[m3, 0], mid[m3, 1], mid[m3, 2]
            out_t += [np.stack([t[:, 0], x, z], 1), np.stack([x, t[:, 1], y], 1),
                      np.stack([z, y, t[:, 2]], 1), np.stack([x, y, z], 1)]
            out_p += [parent[m3]] * 4
        T = np.concatenate(out_t)
        parent = np.concatenate(out_p)
    return V, T, parent


def tri_area(V, T):
    return 0.5 * np.linalg.norm(
        np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def vertex_normals(V, T):
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        for j in range(3):
            n[:, j] += np.bincount(T[:, k], weights=fn[:, j], minlength=len(V))
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


class Smoother:

    def __init__(self, E, n):
        src = np.concatenate([E[:, 0], E[:, 1]])
        dst = np.concatenate([E[:, 1], E[:, 0]])
        o = np.argsort(src, kind="stable")
        self.idx = dst[o]
        deg = np.bincount(src, minlength=n)
        self.starts = np.concatenate([[0], np.cumsum(deg)[:-1]])
        self.deg = np.maximum(deg, 1).astype(np.float32)

    def __call__(self, P, rounds, tick=None):
        one_d = P.ndim == 1
        if one_d:
            P = P[:, None]
        for i in range(int(rounds)):
            P = np.add.reduceat(P[self.idx], self.starts, axis=0) / self.deg[:, None]
            if tick is not None and i % 8 == 7:
                tick(8)
        return P[:, 0] if one_d else P


def crease_field(V, T, E, L, rounds=(1, 4, 16, 48, 144), base=0.075, say=None):
    n = len(V)
    sm = Smoother(E, n)
    el = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    hl = (np.bincount(E[:, 0], weights=el, minlength=n)
          + np.bincount(E[:, 1], weights=el, minlength=n)) / sm.deg
    hl = np.maximum(sm(hl.astype(np.float32), 4), 1e-20)
    h = float(el.mean())
    r_cap = max(16.0, 2.0 * (L / (100.0 * h)) ** 2)
    rounds = [r for r in rounds if r <= r_cap]
    total = float(rounds[-1])
    done = [0.0]

    def tick(k):
        done[0] += k
        if say is not None:
            say(min(1.0, done[0] / total))

    prev = sm(V.astype(np.float32), rounds[0])
    prev_r = rounds[0]
    bands = []
    for k, r in enumerate(rounds[1:]):
        N = vertex_normals(prev.astype(np.float64), T).astype(np.float32)
        Q = sm(prev, r - prev_r, tick)
        bands.append(((Q - prev) * N).sum(1) / hl / (base * 2 ** k))
        prev, prev_r = Q, r
    return bands


def csr(pairs, n, w):
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    ww = np.concatenate([w, w])
    o = np.argsort(src, kind="stable")
    deg = np.bincount(src, minlength=n)
    starts = np.concatenate([[0], np.cumsum(deg)[:-1]])
    return starts, deg, dst[o], ww[o], src[o]


def distance_from(mask, starts, deg, idx, w):
    D = np.where(mask, 0.0, np.inf)
    F = np.nonzero(mask)[0]
    while len(F):
        cnt = deg[F]
        tot = int(cnt.sum())
        if tot == 0:
            break
        off = np.repeat(np.cumsum(cnt) - cnt, cnt)
        pos = np.repeat(starts[F], cnt) + (np.arange(tot) - off)
        dst = idx[pos]
        cand = np.repeat(D[F], cnt) + w[pos]
        better = cand < D[dst]
        dst, cand = dst[better], cand[better]
        if not len(dst):
            break
        np.minimum.at(D, dst, cand)
        F = np.unique(dst)
    return D


def rainfall(H, deg, idx, src_sorted):
    n = len(H)
    par = np.arange(n)
    if len(idx):
        o = np.lexsort((idx, H[idx], src_sorted))
        f = np.nonzero(deg > 0)[0]
        bn = idx[o][(np.cumsum(deg) - 1)[f]]
        up = (H[bn] > H[f]) | ((H[bn] == H[f]) & (bn > f))
        par[f[up]] = bn[up]
        while True:
            nn = par[par]
            if np.array_equal(nn, par):
                break
            par = nn
    _, lab = np.unique(par, return_inverse=True)
    return lab


def border_mask(face_part, pairs, rings):
    a, b = pairs[:, 0], pairs[:, 1]
    m = face_part[a] != face_part[b]
    bd = np.zeros(len(face_part), dtype=bool)
    bd[a[m]] = True
    bd[b[m]] = True
    for _ in range(rings):
        m = bd[a] | bd[b]
        bd = bd.copy()
        bd[a[m]] = True
        bd[b[m]] = True
    return bd


FOLD_LEVELS = (3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 24.0, 30.0, 36.0, 48.0, 72.0, np.inf)
DEPTH_LEVELS = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, np.inf)
FOLD_STEP = 6.0


def pair_fold(V, T, pairs):
    cen = V[T].mean(1)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-30)[:, None]
    a, b = pairs[:, 0], pairs[:, 1]
    ang = np.degrees(np.arccos(np.clip((fn[a] * fn[b]).sum(1), -1.0, 1.0)))
    return np.where(((cen[b] - cen[a]) * fn[a]).sum(1) > 0, ang, 0.0)


def flood(seed, pairs, w, fold, c, fold_levels=FOLD_LEVELS, depth_levels=DEPTH_LEVELS):
    lab = np.array(seed, dtype=np.int64)
    n = len(lab)
    sub = (lab[pairs[:, 0]] < 0) | (lab[pairs[:, 1]] < 0)
    if not sub.any():
        return lab
    pr, hh = pairs[sub], fold[sub]
    a, b = pr[:, 0], pr[:, 1]
    hc = csr(pr, n, hh)[3]
    starts, deg, idx, wc, _ = csr(pr, n, w[sub] * (1.0 + hh / FOLD_STEP))
    cdst = c[idx]
    for lv in fold_levels:
        for lc in depth_levels:
            open_a, open_b = lab[a] >= 0, lab[b] >= 0
            m = (open_a != open_b) & (hh <= lv)
            m &= np.where(open_a, c[b], c[a]) <= lc
            if not m.any():
                continue
            wl = np.where((hc <= lv) & (cdst <= lc), wc, np.inf)
            D = np.where(lab >= 0, 0.0, np.inf)
            F = np.unique(np.where(open_a[m], a[m], b[m]))
            while len(F):
                cnt = deg[F]
                tot = int(cnt.sum())
                if not tot:
                    break
                off = np.repeat(np.cumsum(cnt) - cnt, cnt)
                pos = np.repeat(starts[F], cnt) + (np.arange(tot) - off)
                dst = idx[pos]
                cand = np.repeat(D[F], cnt) + wl[pos]
                src = np.repeat(F, cnt)
                ok = cand < D[dst]
                dst, cand, src = dst[ok], cand[ok], src[ok]
                if not len(dst):
                    break
                o = np.lexsort((cand, dst))
                dst, cand, src = dst[o], cand[o], src[o]
                first = np.r_[True, dst[1:] != dst[:-1]]
                dst, cand, src = dst[first], cand[first], src[first]
                D[dst] = cand
                lab[dst] = lab[src]
                F = dst
    return lab


def components(lab, pairs):
    a, b = pairs[:, 0], pairs[:, 1]
    m = lab[a] == lab[b]
    a, b = a[m], b[m]
    r = np.arange(len(lab))
    while len(a):
        ra, rb = r[a], r[b]
        m = ra != rb
        if not m.any():
            break
        a, b, ra, rb = a[m], b[m], ra[m], rb[m]
        np.minimum.at(r, np.maximum(ra, rb), np.minimum(ra, rb))
        while True:
            nn = r[r]
            if np.array_equal(nn, r):
                break
            r = nn
    return np.unique(r, return_inverse=True)[1]


DARK_DIRS = 96
DARK_PATCH = 10.0
DARK_WEIGHT = 1e-6
DARK_SHARE = 0.05


def _sphere(n):
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)


def _ray_tree(V, T):
    try:
        from mathutils.bvhtree import BVHTree
    except Exception:
        return None
    return BVHTree.FromPolygons(V.tolist(), T.tolist())


def dark_faces(V, T, tree=None, n_dirs=DARK_DIRS, say=None):
    nF = len(T)
    dark = np.zeros(nF, dtype=bool)
    if nF < 4:
        return dark, tree
    if tree is None:
        tree = _ray_tree(V, T)
    if tree is None:
        return dark, None
    P = V[T]
    cen = P.mean(1)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(ln, 1e-30)[:, None]
    lo = V.min(0)
    span = float((V.max(0) - lo).max()) or 1.0
    g = max(DARK_PATCH * float(np.sqrt(np.mean(ln) * 0.5)) * 1.5, span / 4000.0)
    q = np.floor((cen - lo) / g).astype(np.int64)
    side = np.argmax(np.abs(nrm), axis=1)
    side = side * 2 + (nrm[np.arange(nF), side] > 0)
    key = ((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]) * 6 + side
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnt = np.diff(np.r_[starts, nF])
    n_patch = len(starts)
    probes = np.stack([order[starts], order[starts + cnt // 2], order[starts + cnt - 1]], 1)
    dirs = _sphere(n_dirs)
    best = np.empty(probes.shape, dtype=np.int64)
    for i in range(0, n_patch, 20000):
        pr = probes[i:i + 20000]
        best[i:i + 20000] = np.argmax(np.abs(nrm[pr] @ dirs.T), axis=2)
    eps = span * 2e-5
    dl = [tuple(d) for d in dirs.tolist()]
    cl = cen.tolist()
    pl, bl = probes.tolist(), best.tolist()
    ray = tree.ray_cast
    seen = bytearray(n_patch)
    last = 0
    for pi in range(n_patch):
        if say is not None and pi % 4000 == 0:
            say(pi / n_patch)
        got = False
        fs = pl[pi]
        for k in range(3):
            f = fs[k]
            if k and f == fs[k - 1]:
                continue
            cx, cy, cz = cl[f]
            for j in (bl[pi][k], last):
                d = dl[j]
                for sg in (1.0, -1.0):
                    dx, dy, dz = d[0] * sg, d[1] * sg, d[2] * sg
                    if ray((cx + dx * eps, cy + dy * eps, cz + dz * eps), (dx, dy, dz))[0] is None:
                        got = True
                        break
                if got:
                    break
            if got:
                break
        if not got:
            for k in range(3):
                f = fs[k]
                if k and f == fs[k - 1]:
                    continue
                cx, cy, cz = cl[f]
                for j in range(k, n_dirs, 3 if k else 1):
                    d = dl[j]
                    if ray((cx + d[0] * eps, cy + d[1] * eps, cz + d[2] * eps), d)[0] is None:
                        got = True
                        last = j
                        break
                if got:
                    break
        if got:
            seen[pi] = 1
    seen = np.frombuffer(seen, dtype=np.uint8).astype(bool)
    dark[order] = ~np.repeat(seen, cnt)
    return dark, tree


def dark_bodies(V, T, dark, pairs, tree, n_dirs=48):
    if tree is None or not dark.any():
        return []
    body = components(np.zeros(len(T), dtype=np.int64), pairs)
    nb = int(body.max()) + 1
    if nb < 2:
        return []
    lit = np.bincount(body, weights=~dark, minlength=nb) > 0
    if lit.all():
        return []
    cen = V[T].mean(1)
    span = float(np.ptp(V, axis=0).max()) or 1.0
    eps = span * 2e-5
    dl = [tuple(d) for d in _sphere(n_dirs).tolist()]
    order = np.argsort(body, kind="stable")
    at = np.searchsorted(body[order], np.arange(nb + 1))
    links = []
    for b in np.flatnonzero(~lit).tolist():
        fs = order[at[b]:at[b + 1]]
        hit_lit, hit_any = [], []
        for f in fs[np.linspace(0, len(fs) - 1, min(8, len(fs))).astype(np.int64)].tolist():
            cx, cy, cz = cen[f].tolist()
            for d in dl:
                hit = tree.ray_cast((cx + d[0] * eps, cy + d[1] * eps, cz + d[2] * eps), d)
                if hit[0] is None or body[hit[2]] == b:
                    continue
                hit_any.append(hit[2])
                if lit[body[hit[2]]]:
                    hit_lit.append(hit[2])
        hits = hit_lit or hit_any
        if hits:
            links.append((int(fs[0]), np.array(hits, dtype=np.int64)))
    return links


def settle_borders(cell, c, mask, area, V, T, pairs, w, min_open=0.2):
    n_cell = int(cell.max()) + 1
    tot = np.bincount(cell, weights=area, minlength=n_cell)
    out = np.bincount(cell, weights=area * ~mask, minlength=n_cell)
    free = mask & (out >= min_open * tot)[cell]
    if not free.any():
        return cell
    lab = flood(np.where(free, -1, cell), pairs, w, pair_fold(V, T, pairs), c)
    left = lab < 0
    lab[left] = cell[left]
    return lab


class Merger:

    def __init__(self, lab, c, pairs, plen, area, lo_c=0.5, cap=1.5):
        a, b = pairs[:, 0], pairs[:, 1]
        la, lb = lab[a], lab[b]
        m = la != lb
        lo, hi = np.minimum(la[m], lb[m]), np.maximum(la[m], lb[m])
        n = self.n = int(lab.max()) + 1
        key, inv = np.unique(lo * np.int64(n) + hi, return_inverse=True)
        w = plen[m]
        cd = c.copy()
        np.maximum.at(cd, a, c[b])
        np.maximum.at(cd, b, c[a])
        depth = np.clip((np.maximum(cd[a[m]], cd[b[m]]) - lo_c) / (cap - lo_c), 0, 1)
        wsum = np.bincount(inv, weights=w, minlength=len(key))
        dsum = np.bincount(inv, weights=w * depth, minlength=len(key))
        self.base_size = np.bincount(lab, weights=area, minlength=n)
        self.size = self.base_size.tolist() + [0.0] * n
        self.smooth = np.bincount(lab, weights=area * (c < lo_c * 2), minlength=n).tolist() + [0.0] * n
        self.nbr = [dict() for _ in range(2 * n)]
        for x, y, ws, ds in zip((key // n).tolist(), (key % n).tolist(), wsum.tolist(), dsum.tolist()):
            self.nbr[x][y] = self.nbr[y][x] = [ws, ds]
        self.alive = bytearray(2 * n)
        self.alive[:n] = b"\x01" * n
        self.merges = []
        self.nxt = n
        self.live = n

    def run(self, cost, stop=None, tick=None):
        nbr, alive, size = self.nbr, self.alive, self.size
        heap = [(cost(x, y, e), x, y) for x in range(self.nxt) if alive[x]
                for y, e in nbr[x].items() if x < y]
        heapq.heapify(heap)
        count = 0
        while heap:
            cst, x, y = heapq.heappop(heap)
            if not (alive[x] and alive[y]):
                continue
            if stop is not None and cst > stop:
                break
            nxt = self.nxt
            alive[x] = alive[y] = 0
            alive[nxt] = 1
            size[nxt] = size[x] + size[y]
            self.smooth[nxt] = self.smooth[x] + self.smooth[y]
            nb = {}
            for src in (nbr[x], nbr[y]):
                for o, e in src.items():
                    if o == x or o == y:
                        continue
                    t = nb.get(o)
                    if t is None:
                        nb[o] = [e[0], e[1]]
                    else:
                        t[0] += e[0]
                        t[1] += e[1]
            nbr[x] = nbr[y] = None
            nbr[nxt] = nb
            for o, e in nb.items():
                no = nbr[o]
                no.pop(x, None)
                no.pop(y, None)
                no[nxt] = e
                heapq.heappush(heap, (cost(nxt, o, e), nxt, o))
            self.merges.append((x, y, cst))
            self.nxt += 1
            self.live -= 1
            count += 1
            if tick is not None and count % 2000 == 0:
                tick()

    def roots(self):
        return [x for x in range(self.nxt) if self.alive[x]]

    def root_of(self):
        par = np.arange(self.nxt)
        for i, (x, y, _) in enumerate(self.merges):
            par[x] = par[y] = self.n + i
        while True:
            nn = par[par]
            if np.array_equal(nn, par):
                return par
            par = nn

    def mark_texture(self, interior, discount=0.25, min_cells=12, min_similar=3):
        nbr, size = self.nbr, self.size
        ids = self.roots()
        perim = {x: sum(e[0] for e in nbr[x].values()) or 1e-30 for x in ids}

        def similar(x, y):
            return size[x] < 3 * size[y] and size[y] < 3 * size[x]

        tex = set()
        for x in ids:
            k = sum(1 for y, e in nbr[x].items()
                    if similar(x, y) and e[1] > 0.5 * e[0] and e[0] > 0.08 * perim[x])
            if k >= min_similar:
                tex.add(x)
        for _ in range(6):
            add = [x for x in ids if x not in tex and
                   sum(e[0] for y, e in nbr[x].items()
                       if y in tex and similar(x, y) and e[1] > 0.5 * e[0]) > 0.3 * perim[x]]
            if not add:
                break
            tex.update(add)
        group = {x: x for x in tex}

        def find(x):
            while group[x] != x:
                group[x] = group[group[x]]
                x = group[x]
            return x

        for x in tex:
            for y, e in nbr[x].items():
                if y in tex and similar(x, y) and e[1] > 0.5 * e[0]:
                    group[find(x)] = find(y)
        count = {}
        for x in tex:
            count[find(x)] = count.get(find(x), 0) + 1
        tex = {x for x in tex if count[find(x)] >= min_cells}

        def medians():
            sizes = {}
            for x in tex:
                sizes.setdefault(find(x), []).append(size[x])
            return {r: float(np.median(v)) for r, v in sizes.items()}

        med = medians()
        for x in tex:
            for y in nbr[x]:
                if y in tex:
                    rx, ry = find(x), find(y)
                    if rx != ry and med[rx] < 3 * med[ry] and med[ry] < 3 * med[rx]:
                        group[rx] = ry
                        med[ry] = max(med[rx], med[ry])
        med = medians()
        for _ in range(8):
            add = []
            for x in ids:
                if x in tex:
                    continue
                wt = {}
                for y, e in nbr[x].items():
                    if y in tex:
                        r = find(y)
                        wt[r] = wt.get(r, 0.0) + e[0]
                if wt:
                    r = max(wt, key=wt.get)
                    if wt[r] > 0.4 * perim[x] and size[x] < 12 * med[r]:
                        add.append((x, r))
            if not add:
                break
            for x, r in add:
                tex.add(x)
                group[x] = r
        smooth = self.smooth
        for _ in range(8):
            tot, cre = {}, {}
            for x in tex:
                r = find(x)
                tot[r] = tot.get(r, 0.0) + size[x]
                cre[r] = cre.get(r, 0.0) + size[x] - smooth[x]
            add = []
            for x in ids:
                if x in tex or size[x] <= 0:
                    continue
                dx = interior[x]
                if dx < 0.15:
                    continue
                wt = {}
                for y, e in nbr[x].items():
                    if y in tex:
                        r = find(y)
                        wt[r] = wt.get(r, 0.0) + e[0]
                if wt:
                    r = max(wt, key=wt.get)
                    if dx >= 0.6 * cre[r] / tot[r]:
                        add.append((x, r))
            if not add:
                break
            for x, r in add:
                tex.add(x)
                group[x] = r
        for x in tex:
            for y, e in nbr[x].items():
                if y in tex and x < y and find(x) == find(y):
                    e[1] *= discount
        return tex


def labels_at(n, ma, mb, k):
    n_do = int(max(0, min(len(ma), n - k)))
    parent = np.arange(n + len(ma))
    idx = n + np.arange(n_do)
    parent[ma[:n_do]] = idx
    parent[mb[:n_do]] = idx
    r = parent
    while True:
        nn = r[r]
        if np.array_equal(nn, r):
            break
        r = nn
    _, lab = np.unique(r[:n], return_inverse=True)
    return lab


def scan(V, T, progress=None, t_crease=1.0, stop1=0.5, power=4.0, q=0.1, settle=True,
         hide=True):
    def say(f, text):
        if progress is not None and progress(f, text) is False:
            raise Cancelled()

    say(0.01, "Reading the mesh")
    T_in = np.asarray(T, dtype=np.int64)
    V, T, keep = weld(V, T_in)
    nF = len(T)
    if nF < 4:
        return dict(cell=np.zeros(len(T_in), dtype=np.int32), ma=np.zeros(0, np.int32),
                    mb=np.zeros(0, np.int32), cost=np.zeros(0), adj=np.zeros((0, 2), np.int32),
                    area=np.ones(1), suggest=1, shells=1, texture=0, hidden=0.0)
    V = V - (V.min(0) + V.max(0)) / 2
    area0 = tri_area(V, T)
    parent = None
    V0n = len(V)
    Vr, Tr, par_r = refine(V, T, (float(area0.sum()) or 1.0) ** 0.5 / REFINE_DIV)
    if len(Tr) != nF:
        V, T, parent = Vr, Tr, par_r
    del Vr, Tr, par_r
    nF0, nF = nF, len(T)
    E, pairs, plen = mesh_graph(V, T)
    area = tri_area(V, T)
    A = float(area.sum()) or 1.0
    L = A ** 0.5
    h = float(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).mean()) or 1.0

    dark, ray_tree = np.zeros(nF, dtype=bool), None
    if hide:
        say(0.02, "Looking for what is hidden inside")
        dark, ray_tree = dark_faces(V, T, say=lambda f: say(0.02 + 0.06 * f,
                                                             "Looking for what is hidden inside"))
        if dark.all():
            dark[:] = False
    area_m, plen_m = area, plen
    if dark.any():
        area_m = np.where(dark, area * DARK_WEIGHT, area)
        plen_m = np.where(dark[pairs[:, 0]] | dark[pairs[:, 1]], plen * DARK_WEIGHT, plen)

    shut_in = dark_bodies(V, T, dark, pairs, ray_tree)
    del ray_tree

    def merger(lab):
        m = Merger(lab, c, pairs, plen_m, area_m)
        for f, seen in shut_in:
            x = int(lab[f])
            y = int(np.bincount(lab[seen]).argmax())
            if x != y and y not in m.nbr[x]:
                m.nbr[x][y] = m.nbr[y][x] = [1e-30, 0.0]
        return m

    say(0.08, "Looking for creases")
    bands = crease_field(V, T, E, L, say=lambda f: say(0.08 + 0.52 * f, "Looking for creases"))
    c = np.max([bd[T].mean(1) for bd in bands], axis=0).astype(np.float64)
    del bands

    say(0.62, "Growing the parts")
    cen = V[T].mean(1)
    wpair = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1)
    starts, deg, idx, w, src_sorted = csr(pairs, nF, wpair)
    mask = c >= t_crease
    D = distance_from(mask, starts, deg, idx, w)
    fin = np.isfinite(D)
    D[~fin] = (D[fin].max() if fin.any() else 1.0) * 2 + 1
    H = np.where(mask, -(c - t_crease) * 1e-3 * h, D)
    lab = rainfall(H, deg, idx, src_sorted)
    del D, H, starts, deg, idx, w, src_sorted

    say(0.72, "Joining what belongs together")
    M = merger(lab)
    a_ref = 2e-5 * A

    def cost1(x, y, e):
        return (e[1] / e[0]) * min(1.0, min(M.smooth[x], M.smooth[y]) / a_ref) ** 0.5

    def cost2(x, y, e):
        sm = min(M.smooth[x], M.smooth[y])
        return (e[1] / e[0]) ** power * min(1.0, sm / a_ref) ** 0.5 * (max(sm, 1e-30) / A) ** q

    M.run(cost1, stop=stop1, tick=lambda: say(0.74, "Joining what belongs together"))
    if settle:
        say(0.76, "Tidying the borders")
        reg = M.root_of()[lab]
        reg2 = settle_borders(np.unique(reg, return_inverse=True)[1], c, mask, area_m,
                              V, T, pairs, wpair)
        lab = components(reg2, pairs)
        del reg, reg2
        M = merger(lab)
        M.run(cost1, stop=stop1, tick=lambda: say(0.79, "Tidying the borders"))
    if dark.any():
        reg = M.root_of()[lab]
        dim = (np.bincount(reg, weights=area * ~dark) < DARK_SHARE * np.bincount(reg, weights=area))[reg]
        dim &= ~dark
        del reg
        if dim.any():
            dark = dark | dim
            area_m = np.where(dark, area * DARK_WEIGHT, area)
            plen_m = np.where(dark[pairs[:, 0]] | dark[pairs[:, 1]], plen * DARK_WEIGHT, plen)
            M = merger(lab)
            M.run(cost1, stop=stop1, tick=lambda: say(0.80, "Tidying the borders"))
        del dim
    hidden = float(area[dark].sum() / A)
    roots1 = M.roots()
    n1 = len(roots1)
    n_merge1 = len(M.merges)
    leaf_of = np.full(M.nxt + n1 + 8, -1, dtype=np.int64)
    leaf_of[roots1] = np.arange(n1)
    cell = leaf_of[M.root_of()[lab]]

    area = area_m
    rings = int(np.clip(round(L / 200 / h), 1, 4))
    inner = ~border_mask(cell, pairs, rings)
    ia = np.bincount(cell, weights=area * inner, minlength=n1)
    ic = np.bincount(cell, weights=area * inner * (c >= 1.0), minlength=n1)
    sz1 = np.bincount(cell, weights=area, minlength=n1)
    interior_leaf = np.where(ia > 0.3 * sz1, ic / np.maximum(ia, 1e-30), 0.0)
    interior = np.zeros(M.nxt)
    interior[roots1] = interior_leaf
    tex = M.mark_texture(interior)

    adj = [(leaf_of[x], leaf_of[y]) for x in roots1 for y in M.nbr[x] if x < y]
    adj = np.array(adj, dtype=np.int32).reshape(-1, 2)

    say(0.82, "Building the part tree")
    M.run(cost2, tick=lambda: say(0.86, "Building the part tree"))
    node = {x: int(leaf_of[x]) for x in roots1}
    ma, mb, cost = [], [], []
    for i, (x, y, cst) in enumerate(M.merges[n_merge1:]):
        new = n1 + len(ma)
        ma.append(node[x])
        mb.append(node[y])
        cost.append(min(float(cst), 1.0))
        node[M.n + n_merge1 + i] = new
    left = sorted(M.roots(), key=lambda x: M.size[x])
    shells = len(left)
    if shells > 1:
        big = left[-1]
        cur = node[big]
        for x in left[:-1]:
            new = n1 + len(ma)
            ma.append(node[x])
            mb.append(cur)
            cost.append(2.0)
            cur = new
    ma = np.array(ma, dtype=np.int32)
    mb = np.array(mb, dtype=np.int32)
    cost = np.array(cost, dtype=np.float64)

    suggest = suggest_count(n1, cost, shells)
    if parent is not None:
        key = parent * np.int64(n1) + cell
        o = np.lexsort((area, key))
        ks, ar = key[o], area[o]
        first = np.r_[True, ks[1:] != ks[:-1]]
        tot = np.add.reduceat(ar, np.nonzero(first)[0])
        uk = ks[first]
        o2 = np.lexsort((tot, uk // n1))
        last = np.r_[(uk // n1)[o2][1:] != (uk // n1)[o2][:-1], True]
        cell0 = np.zeros(nF0, dtype=np.int64)
        cell0[(uk // n1)[o2][last]] = (uk % n1)[o2][last]
        cell = cell0
    cell_in = np.zeros(len(T_in), dtype=np.int32)
    cell_in[keep] = cell
    say(1.0, "Done")
    return dict(cell=cell_in, ma=ma, mb=mb, cost=cost, adj=adj, area=sz1,
                suggest=int(suggest), shells=int(shells), texture=int(len(tex)),
                hidden=hidden)


REFINE_DIV = 250.0

CLEAR_BORDER = 0.3


def suggest_count(n, cost, shells=1, lo=2, hi=200):
    if n <= 2:
        return max(1, n)
    k = n - int(np.count_nonzero(np.asarray(cost) < CLEAR_BORDER))
    return int(max(lo, min(hi, k, n)))
