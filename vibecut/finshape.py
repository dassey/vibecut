import math

import numpy as np

try:
    from mathutils.bvhtree import BVHTree
except ImportError:
    BVHTree = None

DEFAULTS = dict(
    angle=60.0,
    layer=0.2,
    wall=0.84,
    tip=0.5,
    taper=1.0,
    reach=3.5,
    side=0.35,
    nub=0.5,
    nub_step=6.0,
    ledge=1.2,
    bridge=12.0,
    arches=True,
    on_model=True,
    pitch=0.0,
)

STEP = 0.5
FOOT_H = 0.6
FOOT_MIN, FOOT_MAX = 1.6, 3.0
LOW = 0.6
STEEP = 1.3
DIRS = 12
MAX_FINS = 400


class Columns:

    def __init__(self, V, T, pitch):
        V = np.asarray(V, dtype=np.float64)
        T = np.asarray(T, dtype=np.int64)
        self.p = p = float(pitch)
        lo, hi = V.min(0), V.max(0)
        self.o = lo[:2] - p * np.array([1.0 + 0.3819660113, 1.0 + 0.2360679775])
        self.nx, self.ny = (np.ceil((hi[:2] - self.o) / p).astype(int) + 2).tolist()
        self.zmin = float(lo[2]) - 5.0
        self.H = float(hi[2]) - self.zmin + 50.0
        v = V[T]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        ln = np.linalg.norm(n, axis=1)
        keep = np.abs(n[:, 2]) > 1e-9 * np.maximum(ln, 1e-30)
        v, n, ln = v[keep], n[keep], ln[keep]
        a = np.ceil((v[:, :, :2].min(1) - self.o) / p).astype(np.int64)
        b = np.floor((v[:, :, :2].max(1) - self.o) / p).astype(np.int64)
        w = np.maximum(b - a + 1, 0)
        cnt = w[:, 0] * w[:, 1]
        use = np.flatnonzero(cnt)
        cells, zs, nrm, sgn = [], [], [], []
        k = 0
        cum = np.cumsum(cnt[use])
        while k < len(use):
            base = cum[k - 1] if k else 0
            e = max(k + 1, int(np.searchsorted(cum, base + 3000000, side="right")))
            t = use[k:e]
            k = e
            c = cnt[t]
            r = np.repeat(np.arange(len(t)), c)
            loc = np.arange(len(r)) - np.repeat(np.cumsum(c) - c, c)
            i = a[t, 0][r] + loc % w[t, 0][r]
            j = a[t, 1][r] + loc // w[t, 0][r]
            x, y = self.o[0] + i * p, self.o[1] + j * p
            q = v[t][r]
            s = np.sign(n[t, 2])[r]
            ok = np.ones(len(r), dtype=bool)
            for m in range(3):
                A, B = q[:, m], q[:, (m + 1) % 3]
                ok &= s * ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])) >= 0
            r, i, j, x, y = r[ok], i[ok], j[ok], x[ok], y[ok]
            nn = n[t][r]
            A = q[ok][:, 0]
            z = A[:, 2] - (nn[:, 0] * (x - A[:, 0]) + nn[:, 1] * (y - A[:, 1])) / nn[:, 2]
            cells.append(j * self.nx + i)
            zs.append(z)
            nrm.append(nn / ln[t][r][:, None])
            sgn.append(np.where(nn[:, 2] < 0, 1, -1))
        if cells:
            cell, z = np.concatenate(cells), np.concatenate(zs)
            nr, sg = np.concatenate(nrm), np.concatenate(sgn)
        else:
            cell, z = np.zeros(0, np.int64), np.zeros(0)
            nr, sg = np.zeros((0, 3)), np.zeros(0, np.int64)
        key = cell * self.H + (z - self.zmin)
        od = np.argsort(key, kind="stable")
        cell, z, nr, sg, key = cell[od], z[od], nr[od], sg[od], key[od]
        wind = np.cumsum(sg)
        first = np.r_[True, cell[1:] != cell[:-1]] if len(cell) else np.zeros(0, bool)
        before = np.r_[0, wind[:-1]] if len(cell) else np.zeros(0, np.int64)
        start = np.maximum.accumulate(np.where(first, np.arange(len(cell)), 0)) if len(cell) else first
        wind = wind - before[start] if len(cell) else wind
        before = wind - sg
        go, out = (before <= 0) & (wind > 0), (before > 0) & (wind <= 0)
        self.uk, self.uz, self.un, self.uc = key[go], z[go], nr[go], cell[go]
        self.dk, self.dz, self.dc = key[out], z[out], cell[out]
        self.dn = nr[out]

    def _cell(self, x, y):
        i = np.rint((x - self.o[0]) / self.p).astype(np.int64)
        j = np.rint((y - self.o[1]) / self.p).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.nx) & (j < self.ny)
        return np.where(ok, j * self.nx + i, -1), ok

    def _lift(self, k, x, y, n):
        c = k[1]
        xc = self.o[0] + (c % self.nx) * self.p
        yc = self.o[1] + (c // self.nx) * self.p
        nz = np.where(np.abs(n[:, 2]) < 0.25, np.copysign(0.25, n[:, 2]), n[:, 2])
        return k[0] - (n[:, 0] * (x - xc) + n[:, 1] * (y - yc)) / nz

    def _find(self, keys, cells, zz, nn, x, y, z, up):
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        shape = x.shape
        x, y, z = x.ravel(), y.ravel(), z.ravel()
        out = np.full(len(x), np.inf if up else -np.inf)
        if not len(keys):
            return out.reshape(shape)
        c, ok = self._cell(x, y)
        zz_ = np.clip(z - self.zmin, 0.0, self.H - 1e-6)
        k = np.searchsorted(keys, c * self.H + zz_)
        if not up:
            k = k - 1
        ok &= (k >= 0) & (k < len(keys))
        k = np.clip(k, 0, len(keys) - 1)
        ok &= cells[k] == c
        out[ok] = self._lift((zz[k[ok]], c[ok]), x[ok], y[ok], nn[k[ok]])
        return out.reshape(shape)

    def under_above(self, x, y, z):
        return self._find(self.uk, self.uc, self.uz, self.un, x, y, z, True)

    def under_below(self, x, y, z):
        return self._find(self.uk, self.uc, self.uz, self.un, x, y, z, False)

    def top_below(self, x, y, z):
        return self._find(self.dk, self.dc, self.dz, self.dn, x, y, z, False)

    def solid(self, x, y, z):
        return self.under_below(x, y, z) > self.top_below(x, y, z)


def auto_pitch(V):
    size = float((V.max(0) - V.min(0))[:2].max())
    return min(0.5, max(0.2, size / 700.0))


def overhangs(col, o):
    skip = max(1, int(round(0.5 / col.p)))
    i, j = col.uc % col.nx, col.uc // col.nx
    x, y, z = col.o[0] + i * col.p, col.o[1] + j * col.p, col.uz
    limit = math.sin(math.radians(o["angle"]))
    lift = z > LOW
    ring = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]

    c = floating(col, o["layer"], least=0.03, spots=True)
    c = c[lift[c]]
    for a, b in ring:
        for d in (o["ledge"] * 0.5, o["ledge"]):
            if len(c):
                c = c[~col.solid(x[c] + a * d, y[c] + b * d, z[c] - 0.5)]
    isl = c[_thin_out(x[c], y[c], z[c], 2.0)]
    if len(isl):
        isl = isl[~_tooth(col, x[isl], y[isl], z[isl], ring)]

    m = np.flatnonzero(lift & (i % skip == 0) & (j % skip == 0) & (-col.un[:, 2] > 0.3))
    m = np.concatenate([m, isl])
    first = len(m) - len(isl)
    N = col.un[m].copy()
    for d in (0.5, 1.0):
        for a, b in ring:
            cc, ok = col._cell(x[m] + a * d, y[m] + b * d)
            k = np.searchsorted(col.uk, cc * col.H + np.clip(z[m] - 1.3 * d - col.zmin, 0, col.H - 1e-6))
            k = np.minimum(k, len(col.uk) - 1)
            ok &= (col.uc[k] == cc) & (np.abs(col.uz[k] - z[m]) < 1.3 * d + 0.1)
            N[ok] += col.un[k[ok]]
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    is_isl = np.arange(len(m)) >= first
    ok = (-N[:, 2] > limit) | is_isl
    near = np.zeros(len(m), dtype=bool)
    for a, b in ring:
        for d in (o["ledge"] * 0.5, o["ledge"]):
            near |= col.solid(x[m] + a * d, y[m] + b * d, np.maximum(z[m] - 1.5, 0.1))
    ok &= ~near | is_isl
    todo = np.flatnonzero(ok)
    if len(todo) and o["bridge"] > 0:
        far = np.full((8, len(todo)), 99.0)
        for r in np.arange(0.5, o["bridge"], 0.5)[::-1]:
            for k, (a, b) in enumerate(ring):
                q = m[todo]
                far[k][col.solid(x[q] + a * r, y[q] + b * r, np.maximum(z[q] - 0.6, 0.1))] = r
        ok[todo[(far[:4] + far[4:]).min(0) <= o["bridge"]]] = False
    m, N, is_isl = m[ok], N[ok], is_isl[ok]
    nz = np.maximum(-N[:, 2], 0.2)
    g = N[:, :2] / nz[:, None]
    t = np.linalg.norm(g, axis=1)
    dirn = np.where(t[:, None] > 1e-6, g / np.maximum(t, 1e-9)[:, None], np.array([1.0, 0.0]))
    return dict(x=x[m], y=y[m], z=z[m], d=dirn, t=t, island=is_isl,
                area=(skip * col.p) ** 2)


def _tooth(col, x, y, z, ring):
    out = np.zeros(len(x), dtype=bool)
    for r in (1.0, 1.6, 2.3, 3.0):
        for a, b in ring:
            hit = col.solid(x + a * r, y + b * r, z - 0.1)
            for q in (0.25, 0.5, 0.75, 1.0):
                hit &= col.solid(x + a * r * q, y + b * r * q, z + 0.5)
            out |= hit
    return out


def _thin_out(x, y, z, r):
    if not len(x):
        return np.zeros(0, dtype=np.int64)
    key = np.floor(x / (r / 2)).astype(np.int64) * 1000003 + np.floor(y / (r / 2)).astype(np.int64) * 1009 \
        + np.floor(z / r).astype(np.int64)
    od = np.lexsort((z, key))
    od = od[np.r_[True, key[od][1:] != key[od][:-1]]]
    od = od[np.argsort(z[od])]
    keep = []
    kx, ky, kz = [], [], []
    for i in od.tolist():
        if keep:
            d = (np.array(kx) - x[i]) ** 2 + (np.array(ky) - y[i]) ** 2 + (np.array(kz) - z[i]) ** 2
            if d.min() < r * r:
                continue
        keep.append(i)
        kx.append(x[i])
        ky.append(y[i])
        kz.append(z[i])
    return np.array(keep, dtype=np.int64)


class Soup:

    def __init__(self):
        self.V, self.T, self.n = [], [], 0
        self.kind = []

    def add(self, V, T, kind):
        self.V.append(V)
        self.T.append(np.asarray(T, dtype=np.int64) + self.n)
        self.kind.append((kind, len(T)))
        self.n += len(V)

    def mesh(self):
        if not self.V:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
        return np.concatenate(self.V), np.concatenate(self.T)


def _loft(soup, P, kind):
    m, r = P.shape[:2]
    a = (np.arange(m - 1)[:, None] * r + np.arange(r)[None, :]).ravel()
    b = (np.arange(m - 1)[:, None] * r + (np.arange(r)[None, :] + 1) % r).ravel()
    T = [np.stack([a, a + r, b], 1), np.stack([b, a + r, b + r], 1)]
    lo, hi = 0, r - 1
    cap = []
    i, j = 0, r - 1
    right = list(range(1, r // 2 + 1))
    left = [0] + list(range(r - 1, r // 2, -1))
    for k in range(len(right) - 1):
        cap.append((left[k], right[k], right[k + 1]))
        cap.append((left[k], right[k + 1], left[k + 1]))
    cap = np.array(cap)
    T.append(cap)
    T.append(cap[:, ::-1] + (m - 1) * r)
    T = np.concatenate(T)
    V = P.reshape(-1, 3)
    v = V[T]
    if np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() < 0:
        T = T[:, ::-1]
    soup.add(V, T, kind)


def _box(soup, c, f, half, z0, z1, kind):
    g = np.array([-f[1], f[0]])
    q = [c - f * half[0] - g * half[1], c + f * half[0] - g * half[1],
         c + f * half[0] + g * half[1], c - f * half[0] + g * half[1]]
    V = np.array([[p[0], p[1], z] for z in (z0, z1) for p in q])
    T = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
         (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    soup.add(V, T, kind)


def _few(A, tol=0.03):
    n = len(A)
    keep = np.zeros(n, dtype=bool)
    keep[[0, n - 1]] = True
    todo = [(0, n - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
        e = np.abs(A[a + 1:b] - (A[a] * (1 - w) + A[b] * w)).max(1)
        k = int(np.argmax(e))
        if e[k] > tol:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.flatnonzero(keep)


class Fins:
    def __init__(self, V, T, opts=None, progress=None):
        self.o = o = dict(DEFAULTS, **(opts or {}))
        V = np.asarray(V, dtype=np.float64)
        self.col = Columns(V, T, o["pitch"] or auto_pitch(V))
        self.Q = overhangs(self.col, o)
        self.mid = V[:, :2].mean(0)
        self.V, self.T, self.tree = V, np.asarray(T), None
        self.soup = Soup()
        self.runs = []
        self.progress = progress
        self.gap = float(o["layer"])
        hw = o["wall"] * 0.5
        tp = o["tip"] * 0.5
        md = 0.5 * (hw + tp)
        t = np.array([0.0, tp, md, hw, hw + o["side"] * 0.5, hw + o["side"]])
        dr = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0]) * o["taper"]
        self.t = np.r_[-t[:0:-1], t]
        self.drop = np.r_[dr[:0:-1], dr]

    def choose(self):
        o, Q = self.o, self.Q
        n = len(Q["x"])
        self.held = np.zeros(n, dtype=bool)
        self.on_model = np.zeros(n, dtype=bool)
        if not n:
            return
        XY = np.stack([Q["x"], Q["y"]], 1) - self.mid
        t = Q["t"]
        along = o["reach"] * (1.0 + np.clip((t - 0.2) / 0.35, 0, 1))
        down = 1.0 + (o["reach"] - 1.0) * np.clip((0.3 - t) / 0.2, 0, 1)
        along[Q["island"]] = np.minimum(along[Q["island"]], 0.8)
        down[Q["island"]] = 0.8
        weight = np.where(Q["island"], 8.0, Q["area"] * (1.3 - 0.5 * np.clip(t, 0, 1)))
        level = np.clip(1.0 - (Q["d"] ** 2).sum(1), 0.0, 1.0)
        F, M, v, w, u = [], [], [], [], []
        for k in range(DIRS):
            a = math.pi * k / DIRS
            f, m = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            F.append(f)
            M.append(m)
            v.append(XY @ m)
            u.append(XY @ f)
            c = Q["d"] @ m
            s = Q["d"] @ f
            w.append(np.sqrt((down * c) ** 2 + (along * s) ** 2 + level * down ** 2))
        bin_ = 0.5
        size = float(np.abs(XY).max()) + 8.0
        nb = int(2 * size / bin_) + 3
        lo = [np.clip(((v[k] - w[k] + size) / bin_).astype(int) + 1, 0, nb - 1) for k in range(DIRS)]
        hi = [np.clip(((v[k] + w[k] + size) / bin_).astype(int) + 1, 0, nb - 1) for k in range(DIRS)]
        for on_model in ((False, True) if o["on_model"] else (False,)):
            banned = np.zeros((DIRS, nb), dtype=bool)
            used = np.zeros(DIRS)
            main = self._main_direction(lo, hi, u, weight, nb)
            for _round in range(MAX_FINS * 3):
                left = np.flatnonzero(~self.held)
                if not len(left) or len(self.runs) >= MAX_FINS:
                    break
                best = (0.0, 0, 0)
                like = np.where(used > 0, 1.6, np.where(np.roll(used, DIRS // 2) > 0, 1.3, 1.0))
                if not used.any():
                    like[main] = 1.6
                for k in range(DIRS):
                    h = np.bincount(lo[k][left], weight[left], nb) - np.bincount(hi[k][left], weight[left], nb)
                    g = np.cumsum(h) * like[k]
                    g[banned[k]] = 0.0
                    i = int(np.argmax(g))
                    if g[i] > best[0]:
                        j = i
                        while j + 1 < nb and g[j + 1] >= g[i] * 0.999 and not banned[k][j + 1]:
                            j += 1
                        best = (float(g[i]), k, (i + j) // 2)
                gain, k, b = best
                if gain < 6.0:
                    break
                off = b * bin_ - size
                hit = left[np.abs(v[k][left] - off) <= w[k][left] * 1.25 + 0.3]
                got, runs = self.raise_line(F[k], M[k], off, hit, u[k], v[k], on_model)
                worth = float(weight[got].sum()) if len(got) else 0.0
                if worth < 4.5:
                    banned[k][max(0, b - 0):b + 1] = True
                    continue
                self.held[got] = True
                self.on_model[got] = on_model
                used[k] += 1
                self.runs += runs
                if self.progress:
                    self.progress(float(self.held.mean()))

    def _main_direction(self, lo, hi, u, weight, nb):
        best = (np.inf, 0)
        for k in range(DIRS):
            left = np.flatnonzero(~self.held)
            goal, cost = 0.02 * float(weight[left].sum()), 0.0
            at = np.round(u[k]).astype(np.int64)
            for _line in range(40):
                if not len(left) or float(weight[left].sum()) <= goal or cost >= best[0]:
                    break
                h = np.bincount(lo[k][left], weight[left], nb) - np.bincount(hi[k][left], weight[left], nb)
                g = np.cumsum(h)
                i = int(np.argmax(g))
                j = i
                while j + 1 < nb and g[j + 1] >= g[i] * 0.999:
                    j += 1
                b = (i + j) // 2
                hit = (lo[k][left] <= b) & (hi[k][left] > b)
                if not hit.any():
                    break
                cost += len(np.unique(at[left[hit]])) + 4.0
                left = left[~hit]
            if cost < best[0]:
                best = (cost, k)
        return best[1]

    def raise_line(self, f, m, off, hit, u, v, on_model):
        Q = self.Q
        got, runs = [], []
        ub = np.round(u[hit] / STEP).astype(int)
        zb = np.round(Q["z"][hit]).astype(int)
        cells = sorted(set(zip(ub.tolist(), zb.tolist())))
        seen, groups = {}, []
        for c in cells:
            if c in seen:
                continue
            g, todo = [], [c]
            seen[c] = len(groups)
            have = set(cells) if not groups else have_all
            have_all = have
            while todo:
                a = todo.pop()
                g.append(a)
                for du in range(-3, 4):
                    for dz in range(-2, 3):
                        q = (a[0] + du, a[1] + dz)
                        if q in have_all and q not in seen:
                            seen[q] = len(groups)
                            todo.append(q)
            groups.append(g)
        which = np.array([seen[c] for c in zip(ub.tolist(), zb.tolist())])
        for gi in range(len(groups)):
            pts = hit[which == gi]
            wall = self.raise_wall(f, m, off, u[pts], Q["z"][pts], on_model)
            if wall is None:
                continue
            i = np.round(u[pts] / STEP).astype(int) - wall["i0"]
            i = np.clip(i, 0, len(wall["zh"]) - 1)
            ok = wall["touch"][i] | wall["touch"][np.maximum(i - 1, 0)] | wall["touch"][np.minimum(i + 1, len(wall["zh"]) - 1)]
            dz = np.abs(wall["zu"][i] - Q["z"][pts])
            ok &= dz <= 0.8 + 0.75 * np.abs(v[pts] - off)
            if ok.any():
                got.append(pts[ok])
                runs.append(wall)
        return (np.concatenate(got) if got else np.zeros(0, dtype=np.int64)), runs

    def _at(self, f, m, off, i, t=None):
        s = np.asarray(i, float) * STEP
        t = np.zeros(1) if t is None else np.asarray(t, float)
        x = self.mid[0] + s[:, None] * f[0] + (off + t)[None, :] * m[0]
        y = self.mid[1] + s[:, None] * f[1] + (off + t)[None, :] * m[1]
        return x, y

    def raise_wall(self, f, m, off, us, zs, on_model):
        o, col = self.o, self.col
        ui = np.round(us / STEP).astype(int)
        i0, i1 = int(ui.min()), int(ui.max())
        I = np.arange(i0, i1 + 1)
        want = np.full(len(I), np.nan)
        od = np.argsort(-zs)
        want[ui[od] - i0] = zs[od]
        have = np.flatnonzero(~np.isnan(want))
        want = np.interp(np.arange(len(I)), have, want[have])
        x, y = self._at(f, m, off, I)
        a = col.under_above(x[:, 0], y[:, 0], want)
        b = col.under_below(x[:, 0], y[:, 0], want)
        zu = np.where(np.abs(a - want) < np.abs(b - want), a, b)
        there = np.abs(zu - want) < 2.5
        if not there.any():
            return None
        cut = np.flatnonzero(np.diff(np.r_[0, there.astype(int), 0]))
        spans = [(p, q) for p, q in zip(cut[::2], cut[1::2])]
        p, q = max(spans, key=lambda s: s[1] - s[0])
        I, zu = I[p:q], zu[p:q]
        zh, zcap = self._top(f, m, off, I, zu)
        floor = self._floor(f, m, off, I, zh)
        n = len(I)
        thin = 1.0 if not on_model else 0.6
        if on_model:
            zl = np.where(np.isneginf(floor), 0.0, floor + self.gap)
            ok = zh - zl >= thin
            ok |= (zl == 0) & (zh >= 0.4)
            if not ok.any():
                return None
            cut = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            p, q = max(zip(cut[::2], cut[1::2]), key=lambda s: s[1] - s[0])
            if q - p < 4:
                return None
            I, zu, zh, zl = I[p:q], zu[p:q], zh[p:q], zl[p:q]
            if float((zh - zl).max()) > 4.0 * max(3.0, len(I) * STEP):
                return None
        else:
            zl = np.where(np.isneginf(floor), 0.0, np.inf)
            low = np.where(np.isneginf(floor), 0.0, floor + max(self.gap, o["side"]))
            left = self._outrigger(f, m, off, I[0], -1, zh[0], blocked=zl[0] > 0)
            right = self._outrigger(f, m, off, I[-1], 1, zh[-1], blocked=zl[-1] > 0)
            if left is not None:
                I = np.r_[left["i"][::-1], I]
                zu = np.r_[np.full(len(left["i"]), np.nan), zu]
                zh = np.r_[left["zh"][::-1], zh]
                zl = np.r_[left["zl"][::-1], zl]
                low = np.r_[left["low"][::-1], low]
            if right is not None:
                I = np.r_[I, right["i"]]
                zu = np.r_[zu, np.full(len(right["i"]), np.nan)]
                zh = np.r_[zh, right["zh"]]
                zl = np.r_[zl, right["zl"]]
                low = np.r_[low, right["low"]]
            for r in (range(1, len(I)), range(len(I) - 2, -1, -1)):
                for k in r:
                    j = k - r.step
                    if zl[j] < np.inf and zl[k] > 0:
                        z = max(low[k], zl[j] + STEP)
                        if z < min(zh[k], zh[j]) - thin:
                            zl[k] = min(zl[k], z)
            ok = zh - zl >= np.where(zl > 0, thin, 0.4)
            if not ok.any():
                return None
            cut = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            best = None
            for p, q in zip(cut[::2], cut[1::2]):
                if not (zl[p:q] == 0).any():
                    continue
                good = np.isfinite(zu[p:q]).sum()
                if best is None or good > best[0]:
                    best = (good, p, q)
            if best is None or best[0] < 1:
                return None
            _g, p, q = best
            I, zu, zh, zl = I[p:q], zu[p:q], zh[p:q], zl[p:q]
            legs = self._arches(zh, zl) if o["arches"] else zl
            if legs is zl:
                I, zu, zh, zl = self._widen(f, m, off, I, zu, zh, zl)
            zl = legs if legs is not zl and len(legs) == len(zh) else zl
            zl = np.minimum(self._climb(zl), np.maximum(zh - 0.4, zl))
        zu = np.where(np.isnan(zu), np.inf, zu)
        touch = zu - zh <= self.gap + 0.9
        if not touch.any() or len(I) < 3:
            return None
        return dict(f=f, m=m, off=off, i0=int(I[0]), zh=zh, zl=zl, zu=np.where(np.isfinite(zu), zu, 1e6),
                    touch=touch, on_model=on_model and bool((zl > 0).any()))

    def _top(self, f, m, off, I, zu):
        col = self.col
        J = np.arange(I[0] - 1, I[-1] + 2)
        ref = np.r_[zu[0], zu, zu[-1]]
        x, y = self._at(f, m, off, J, self.t)
        lev = np.broadcast_to((ref - 2.0)[:, None], x.shape)
        up, dn = col.under_above(x, y, lev), col.under_below(x, y, lev)
        stuck = dn > col.top_below(x, y, lev)
        cap = np.where(stuck, dn, up)
        cap = (cap + self.drop[None, :]).min(1)
        cap = np.where(np.isfinite(cap), cap, 1e6)
        side = cap + np.where(stuck.any(1), 0.0, STEEP * STEP)
        top = np.minimum(np.minimum(cap[1:-1], side[:-2]), side[2:])
        top = np.minimum(top, zu) - self.gap
        for _ in range(2):
            for r in (range(1, len(top)), range(len(top) - 2, -1, -1)):
                for k in r:
                    top[k] = min(top[k], top[k - r.step] + 4.0 * STEP)
        return top, cap[1:-1]

    def _floor(self, f, m, off, I, zh):
        lev = np.maximum(zh - self.o["taper"], zh * 0.5)
        out = np.full(len(I), -np.inf)
        for d in (-1, 0, 1):
            x, y = self._at(f, m, off, np.asarray(I) + d, self.t)
            L = np.broadcast_to(lev[:, None], x.shape)
            fl = self.col.top_below(x, y, L)
            fl = np.where(self.col.under_below(x, y, L) > fl, np.inf, fl)
            out = np.maximum(out, fl.max(1))
        return out

    def _outrigger(self, f, m, off, i, way, z, blocked):
        if not blocked:
            return None
        n = int(max(z - 1.2, 0) / STEP)
        if n < 2:
            return None
        k = np.arange(1, n + 1)
        I = i + way * k
        x, y = self._at(f, m, off, I, self.t)
        lev = (z - 1.0 - k * STEP)
        L = np.broadcast_to(lev[:, None], x.shape)
        bad = self.col.solid(x, y, L).any(1)
        stop = max(0, int(np.argmax(bad)) - 1) if bad.any() else n
        fl = self.col.top_below(x, y, L).max(1)
        fl = np.maximum(np.maximum(fl, np.r_[fl[1:], fl[-1:]]), np.r_[fl[:1], fl[:-1]])
        bed = np.flatnonzero(~np.isfinite(fl[:stop]))
        if not len(bed):
            return None
        e = min(stop, int(bed[0]) + 1 + int(4.0 / STEP))
        ceil = self.col.under_above(x[:e], y[:e], L[:e]).min(1)
        ceil = np.minimum(np.minimum(ceil, np.r_[ceil[1:], ceil[-1:]]), np.r_[ceil[:1], ceil[:-1]])
        zh = np.minimum(z - 0.7 * k[:e] * STEP, ceil - max(self.gap, self.o["side"]) - 0.2)
        fl = fl[:e]
        free = ~np.isfinite(fl)
        return dict(i=I[:e], zh=zh, zl=np.where(free, 0.0, np.inf),
                    low=np.where(free, 0.0, fl + max(self.gap, self.o["side"])))

    def _widen(self, f, m, off, I, zu, zh, zl):
        out = [I, zu, zh, zl]
        for way in (-1, 1):
            e = 0 if way < 0 else -1
            if out[3][e] > 0:
                continue
            h = float(out[2][e])
            base = float((out[3] == 0).sum()) * STEP
            want = max(1.0, 0.18 * h, (max(6.0, 0.3 * float(out[2].max())) - base) * 0.5)
            n = int(round(min(want, 14.0) / STEP))
            if h < 1.0 or n < 1:
                continue
            k = np.arange(1, n + 1)
            J = out[0][e] + way * k
            top = h * (1.0 - k / (n + 1.0)) + 0.4 * k / (n + 1.0)
            x, y = self._at(f, m, off, J, self.t)
            free = self.col.under_above(x, y, np.full(x.shape, -1.0)).min(1)
            bad = free < top + 0.6
            stop = max(0, int(np.argmax(bad)) - 1) if bad.any() else n
            if not stop:
                continue
            J, top = J[:stop], top[:stop]
            add = [J, np.full(stop, np.nan), top, np.zeros(stop)]
            out = [np.r_[a[::-1], b] if way < 0 else np.r_[b, a] for a, b in zip(add, out)]
        return out

    @staticmethod
    def _climb(zl):
        side = []
        for z in (zl, zl[::-1]):
            run, acc = np.empty(len(zl)), np.inf
            for i, h in enumerate(z.tolist()):
                acc = 0.0 if h <= 0 else max(acc, h)
                run[i] = acc
            side.append(run)
        return np.minimum(side[0], side[1][::-1])

    @staticmethod
    def _arches(zh, zl):
        n = len(zh)
        h = float(np.median(zh))
        if h < 10.0:
            return zl
        L = n * STEP
        leg = min(14.0, max(5.0, 0.28 * float(zh.max())))
        span = min(18.0, 2.0 * (h - 5.0) / 1.2)
        if L < 1.8 * leg + 8.0:
            return zl
        k = max(1, int(math.ceil(L / (leg + span))))
        s = (np.arange(n) + 0.5) * STEP
        mid = (np.arange(k) + 0.5) * L / k
        far = np.abs(s[:, None] - mid[None, :]).min(1) - leg * 0.5
        want = np.where(far > 0, 1.2 * far + 0.3, 0.0)
        want = np.minimum(want, zh - 4.0)
        want = np.where(want > 1.0, want, 0.0)
        for c in mid:
            i = np.abs(s - c) <= leg * 0.5
            if (zl[i] > 0).any():
                return zl
        out = np.maximum(zl, want)
        return out

    def solids(self):
        self.lost = 0
        runs, self.runs = self.runs, []
        self._make(runs)
        for _round in range(2):
            if not self._catch():
                break
        return self.soup.mesh()

    def _catch(self):
        V, T = self.soup.mesh()
        other = (Columns(V, T, self.col.p),) if len(T) else ()
        self.air = floating(self.col, self.gap, others=other)
        new = []
        for x, y, z, _a in self.air[self.air[:, 2] > LOW - 0.1]:
            p = np.array([x, y]) - self.mid
            best = None
            for k in range(DIRS):
                a = math.pi * k / DIRS
                f, m = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
                u = np.array([p @ f - 0.5, p @ f, p @ f + 0.5])
                for on_model in ((False, True) if self.o["on_model"] else (False,)):
                    w = self.raise_wall(f, m, float(p @ m), u, np.full(3, z), on_model)
                    if w is None:
                        continue
                    i = int(np.clip(round(float(p @ f) / STEP) - w["i0"], 0, len(w["zh"]) - 1))
                    if abs(w["zu"][i] - z) > 0.6 or w["zu"][i] - w["zh"][i] > self.gap + 0.5:
                        continue
                    cost = float((w["zh"] - w["zl"]).sum()) * (3.0 if on_model else 1.0)
                    if best is None or cost < best[0]:
                        w["must"] = w["i0"] + i
                        best = (cost, w)
                    break
            if best is not None:
                new.append(best[1])
        self._make(new)
        return len(new)

    def _make(self, runs):
        for r in runs:
            if not self._fit(r):
                self.lost += 1
                continue
            self.runs.append(r)
            _loft(self.soup, self._rings(r), "fin")
            if self.o["nub_step"] > 0:
                self._nubs(r)
            if not r["on_model"]:
                self._ribs(r)

    def _rings(self, r, few=True, fat=0.0):
        o = self.o
        zh, zl = np.asarray(r["zh"], float), np.asarray(r["zl"], float)
        n = len(zh)
        I = r["i0"] + np.arange(n)
        h = zh - zl
        tall = float(zh.max())
        hw = 0.5 * (o["wall"] if tall < 60 else o["wall"] * 1.4)
        tip = min(o["tip"] * 0.5, hw * 0.9) + fat
        hw += fat
        zh = zh + fat
        foot = min(FOOT_MAX, max(FOOT_MIN, 0.12 * tall))
        d = np.arange(0.0, foot + o["side"] + 0.01, 0.25)
        fl = []
        for s in (-1, 1):
            x, y = self._at(r["f"], r["m"], r["off"], np.r_[I[0] - 1, I, I[-1] + 1], s * (hw + d))
            free = self.col.under_above(x, y, np.full(x.shape, -1.0)) > FOOT_H + self.gap + 0.2
            far = np.where(free.all(1), len(d), np.argmin(free, 1))
            w = np.clip((far - 1) * 0.25 - o["side"], 0.02, foot)
            w = np.minimum(np.minimum(w[1:-1], w[:-2]), w[2:])
            up = (zl > 0) | (np.r_[zl[:1], zl[:-1]] > 0) | (np.r_[zl[1:], zl[-1:]] > 0)
            w = np.where(up | r.get("slim", np.zeros(n, dtype=bool)), 0.02, w)
            fl.append(w)
        fb = np.where(zl > 0, 0.05, np.minimum(FOOT_H, h * 0.45))
        ft = np.where(zl > 0, 0.05, np.minimum(0.4, h * 0.1))
        tp = np.minimum(o["taper"], h * 0.4)
        one = np.ones(n)
        ring = [(-hw - fl[0], zl), (hw + fl[1], zl), (hw + fl[1], zl + fb), (hw * one, zl + fb + ft),
                (hw * one, zh - tp), (tip * one, zh), (-tip * one, zh), (-hw * one, zh - tp),
                (-hw * one, zl + fb + ft), (-hw - fl[0], zl + fb)]
        A = np.concatenate([np.stack([a, b], 1) for a, b in ring], 1)
        k = _few(A) if few else np.arange(n)
        s = (I[k] * STEP)[:, None]
        t, z = A[k][:, ::2], A[k][:, 1::2]
        return np.stack([self.mid[0] + s * r["f"][0] + (r["off"] + t) * r["m"][0],
                         self.mid[1] + s * r["f"][1] + (r["off"] + t) * r["m"][1], z], 2)

    def _fit(self, r):
        if BVHTree is None:
            return True
        if self.tree is None:
            self.tree = BVHTree.FromPolygons(self.V.tolist(), self.T.tolist())
        r.setdefault("slim", np.zeros(len(r["zh"]), dtype=bool))
        for _round in range(8):
            n = len(r["zh"])
            if n < 3:
                return False
            tmp = Soup()
            _loft(tmp, self._rings(r, few=False, fat=0.08), "")
            V, T = tmp.mesh()
            hits = self.tree.overlap(BVHTree.FromPolygons(V.tolist(), T.tolist()))
            if not hits:
                return True
            zh, zl = r["zh"], r["zl"]
            mi = np.array([a for a, _b in hits])
            fi = np.array([b for _a, b in hits])
            z = self.V[self.T[mi]][:, :, 2]
            m1 = (n - 1) * 10
            at = np.where(fi < 2 * m1, (fi % m1) // 10, np.where(fi < 2 * m1 + 8, 0, n - 2))
            seg = np.where(fi < 2 * m1, fi % 10, 10)
            for q in range(len(fi)):
                for k in (int(at[q]), int(at[q]) + 1):
                    lo, hi, g = float(z[q].min()), float(z[q].max()), int(seg[q])
                    if g in (1, 2, 8, 9) and not r["slim"][k]:
                        r["slim"][k] = True
                    elif g in (4, 5, 6) or lo > zl[k] + 0.6 * (zh[k] - zl[k]):
                        zh[k] = min(zh[k] - 0.05, max(lo - 0.25, zh[k] - 0.6))
                    elif hi < zl[k] + 0.4 * (zh[k] - zl[k]):
                        zl[k] = max(zl[k] + 0.05, min(hi + 0.35, zl[k] + 1.0))
                    else:
                        zh[k] = zl[k] - 1.0
            for w in (range(1, n), range(n - 2, -1, -1)):
                for k in w:
                    j = k - w.step
                    if zl[k] > 0 and zh[j] > zl[j] and zl[j] < zl[k]:
                        zl[k] = max(zl[k], zl[j] + 0.01)
            ok = zh - zl >= np.where(zl > 0, 0.6, 0.4)
            cut = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
            best = None
            for p, q in zip(cut[::2], cut[1::2]):
                stands = r["on_model"] or float((zl[p:q] == 0).sum()) * STEP >= 1.5
                good = int((r["touch"][p:q] & (r["zu"][p:q] - zh[p:q] < 1.5)).sum()) if "zu" in r else q - p
                if stands and good and q - p >= 3 and (best is None or good > best[0]):
                    best = (good, p, q)
            if best is None:
                return False
            _g, p, q = best
            r["i0"] += int(p)
            for name in ("zh", "zl", "zu", "touch", "slim"):
                if name in r:
                    r[name] = r[name][p:q].copy()
        return False

    def _nubs(self, r):
        o = self.o
        good = r["touch"] & (np.abs(r["zu"] - r["zh"]) <= self.gap + 0.35)
        idx = np.flatnonzero(good)
        if not len(idx):
            return
        zh = r["zh"]
        first = [i for i in idx if zh[i] <= zh[max(0, i - 3):i + 4].min() + 1e-6]
        inner = idx[(idx > idx[0]) & (idx < idx[-1])]
        order = first + ([idx[0] + 1, idx[-1] - 1] if len(inner) > 2 else [inner[len(inner) // 2]] if len(inner) else [])
        order += idx.tolist()
        if "must" in r and 0 <= r["must"] - r["i0"] < len(zh):
            order.insert(0, r["must"] - r["i0"])
            first = [order[0]] + first
            good[order[0]] = True
        put = []
        near = o["nub_step"] / STEP
        for q, i in enumerate(order):
            if not good[i] or any(abs(i - j) < (near if q >= len(first) + 2 else near * 0.5) for j in put):
                continue
            put.append(i)
            s = (r["i0"] + i) * STEP
            c = self.mid + s * r["f"] + r["off"] * r["m"]
            _box(self.soup, c, r["f"], (o["nub"] * 0.5, min(o["nub"], o["tip"]) * 0.5),
                 float(zh[i]) - 0.3, float(r["zu"][i]) + 0.05, "nub")
        if r["on_model"]:
            on = np.flatnonzero(r["zl"] > 0)
            for i in ({int(on[0]), int(on[-1]), int(on[len(on) // 2])} if len(on) else ()):
                s = (r["i0"] + i) * STEP
                c = self.mid + s * r["f"] + r["off"] * r["m"]
                at = float(self.col.top_below(c[0], c[1], r["zl"][i] + 0.1))
                if 0.0 < r["zl"][i] - at < self.gap + 0.4:
                    _box(self.soup, c, r["f"], (o["nub"] * 0.5, min(o["nub"], o["tip"]) * 0.5),
                         at - 0.05, float(r["zl"][i]) + 0.3, "nub")
        r["nubs"] = len(put)

    def _ribs(self, r):
        zh, zl = r["zh"], r["zl"]
        tall = float(zh.max())
        if tall < 25.0:
            return
        n = len(zh)
        spots = np.linspace(0, n - 1, max(1, int(round(n * STEP / 30.0))) + 2)[1:-1].astype(int)
        for i in spots:
            if zl[i] > 0 or zh[i] < 20.0:
                bed = np.flatnonzero((zl == 0) & (zh >= 20.0))
                if not len(bed):
                    continue
                i = int(bed[np.argmin(np.abs(bed - i))])
            h = float(zh[i])
            W = min(12.0, max(3.0, 0.13 * h))
            k = np.arange(-int(W / STEP), int(W / STEP) + 1)
            s = (r["i0"] + i) * STEP
            f, m, off = r["m"], -r["f"], -s
            i0 = int(round(r["off"] / STEP))
            J = i0 + k
            top = 0.75 * h * (1.0 - np.abs(k) / (W / STEP + 1.0)) + 0.4
            x, y = self._at(f, m, off, J, self.t)
            free = self.col.under_above(x, y, np.full(x.shape, -1.0)).min(1)
            free = np.minimum(np.minimum(free, np.r_[free[1:], free[-1:]]), np.r_[free[:1], free[:-1]])
            ok = free > np.minimum(top, 3.0) + 0.8
            top = np.minimum(top, free - 0.8)
            c = int(np.argmin(np.abs(k)))
            if not ok[c]:
                continue
            p = c
            while p > 0 and ok[p - 1]:
                p -= 1
            q = c
            while q + 1 < len(k) and ok[q + 1]:
                q += 1
            if q - p < 4:
                continue
            rib = dict(f=f, m=m, off=off, i0=int(J[p]), zh=np.maximum(top[p:q + 1], 0.4),
                       zl=np.zeros(q - p + 1), on_model=False)
            if self._fit(rib):
                _loft(self.soup, self._rings(rib), "rib")


def build(V, T, opts=None, progress=None):
    V = np.asarray(V, dtype=np.float64)
    out = dict(V=np.zeros((0, 3)), T=np.zeros((0, 3), dtype=np.int64), fins=0, nubs=0, need=0.0, held=1.0,
               left=np.zeros((0, 3)), air=np.zeros((0, 4)), islands=0, on_model=0, tall=0.0, kinds=[])
    if not len(T):
        return out
    F = Fins(V, T, opts, progress)
    F.choose()
    Q = F.Q
    if not len(Q["x"]):
        return out
    out["V"], out["T"] = F.solids()
    fin = (Columns(out["V"], out["T"], F.col.p),) if len(out["T"]) else ()
    air = floating(F.col, F.gap, others=fin)
    out["air"] = air[air[:, 2] > LOW - 0.1]
    a = np.where(Q["island"], 0.0, Q["area"])
    out.update(fins=len(F.runs), nubs=sum(r.get("nubs", 0) for r in F.runs), need=float(a.sum()),
               held=float(F.held.mean()), on_model=sum(1 for r in F.runs if r["on_model"]),
               tall=max((float(r["zh"].max()) for r in F.runs), default=0.0),
               left=np.stack([Q["x"], Q["y"], Q["z"]], 1)[~F.held],
               islands=int(Q["island"].sum()),
               kinds=F.soup.kind)
    out["fins_obj"] = F
    return out


def in_the_air(V, T, FV=None, FT=None, o=None, pitch=None, grid=0.5):
    o = dict(DEFAULTS, **(o or {}))
    V = np.asarray(V, dtype=np.float64)
    col = Columns(V, T, pitch or auto_pitch(V))
    fin = Columns(FV, FT, 0.2) if FV is not None and len(FT) else None
    skip = max(1, int(round(grid / col.p)))
    i, j = col.uc % col.nx, col.uc // col.nx
    m = np.flatnonzero((col.uz > 0.3) & (i % skip == 0) & (j % skip == 0) & (-col.un[:, 2] > 0.3))
    x, y, z = col.o[0] + i[m] * col.p, col.o[1] + j[m] * col.p, col.uz[m]
    far = np.full(len(m), 99.0)
    todo = np.arange(len(m))
    for r in np.arange(0.0, 6.01, 0.25):
        k = max(1, int(math.ceil(2 * math.pi * r / 0.4)))
        for a in np.arange(k) * 2 * math.pi / k:
            if not len(todo):
                break
            X, Y, Z = x[todo] + r * math.cos(a), y[todo] + r * math.sin(a), z[todo]
            hit = col.solid(X, Y, Z - o["layer"])
            if fin is not None:
                hit |= fin.solid(X, Y, Z - o["layer"] * 1.6) | fin.solid(X, Y, Z - o["layer"] * 2.6)
            far[todo[hit]] = r
            todo = todo[~hit]
    return x, y, z, far


def floating(col, layer=0.2, least=0.3, others=(), spots=False):
    none = np.zeros(0, dtype=np.int64) if spots else np.zeros((0, 4))

    def solid(x, y, z):
        m = col.solid(x, y, z)
        for c in others:
            m |= c.solid(x, y, z)
        return m

    k = np.ceil(col.uz / layer - 0.5).astype(np.int64)
    mid = (k + 0.5) * layer
    i, j = col.uc % col.nx, col.uc // col.nx
    x, y = col.o[0] + i * col.p, col.o[1] + j * col.p
    use = np.flatnonzero((k > 0) & col.solid(x, y, mid) & ~solid(x, y, mid - layer))
    if not len(use):
        return none
    key = col.uc[use] * 100000 + k[use]
    key, first = np.unique(key, return_index=True)
    use = use[first]
    n = len(use)
    held = np.zeros(n, dtype=bool)
    ea, eb = [], []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if not (a or b):
                continue
            X, Y = x[use] + a * col.p, y[use] + b * col.p
            now, was = col.solid(X, Y, mid[use]), solid(X, Y, mid[use] - layer)
            held |= now & was
            q = (col.uc[use] + a + b * col.nx) * 100000 + k[use]
            at = np.minimum(np.searchsorted(key, q), n - 1)
            hit = key[at] == q
            ea.append(np.flatnonzero(hit))
            eb.append(at[hit])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    root = np.arange(n)
    while True:
        ra, rb = root[ea], root[eb]
        lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
        m = lo != hi
        if not m.any():
            break
        np.minimum.at(root, hi[m], lo[m])
        while True:
            r2 = root[root]
            if np.array_equal(r2, root):
                break
            root = r2
    ok = np.zeros(n, dtype=bool)
    np.logical_or.at(ok, root, held)
    size = np.bincount(root, minlength=n) * col.p ** 2
    bad = np.flatnonzero((np.arange(n) == root) & ~ok & (size > least))
    if not len(bad):
        return none
    cx = np.bincount(root, x[use], n) * col.p ** 2 / np.maximum(size, 1e-9)
    cy = np.bincount(root, y[use], n) * col.p ** 2 / np.maximum(size, 1e-9)
    if spots:
        d = (x[use] - cx[root]) ** 2 + (y[use] - cy[root]) ** 2
        od = np.lexsort((d, root))
        od = od[np.r_[True, root[od][1:] != root[od][:-1]]]
        return use[od[np.isin(root[od], bad)]]
    return np.stack([cx[bad], cy[bad], k[use][bad] * layer, size[bad]], 1)
