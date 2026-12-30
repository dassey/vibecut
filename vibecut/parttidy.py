import heapq

import numpy as np

THIN = 1.2


class Surface:

    def __init__(self, V, T):
        V = np.asarray(V, dtype=np.float64)
        T = np.asarray(T, dtype=np.int64)
        lo, size = V.min(0), float((V.max(0) - V.min(0)).max()) or 1.0
        q = np.round((V - lo) / size * 1e6).astype(np.int64)
        _, w = np.unique((q[:, 0] * 2000003 + q[:, 1]) * 2000003 + q[:, 2], return_inverse=True)
        W = w.reshape(-1)[T]
        A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        self.area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
        self.mid = (A + B + C) / 3.0
        a, b = W.ravel(), W[:, [1, 2, 0]].ravel()
        f = np.repeat(np.arange(len(T)), 3)
        key = np.minimum(a, b) * np.int64(W.max() + 1) + np.maximum(a, b)
        o = np.argsort(key, kind="stable")
        ks = key[o]
        s = np.flatnonzero((ks[1:] == ks[:-1]) & (a[o[1:]] != b[o[1:]]))
        e = o[s]
        self.f1, self.f2 = f[e], f[o[s + 1]]
        p, r = T.ravel(), T[:, [1, 2, 0]].ravel()
        self.len = np.linalg.norm(V[p[e]] - V[r[e]], axis=1)


class Patches:

    def __init__(self, surf, part, cell=None):
        part = np.asarray(part, dtype=np.int64)
        n_p = int(part.max()) + 1
        if cell is None:
            key = part
        else:
            key = np.asarray(cell, dtype=np.int64) * n_p + part
        used, atom = np.unique(key, return_inverse=True)
        atom = atom.reshape(-1)
        n = len(used)
        x, y = atom[surf.f1], atom[surf.f2]
        m = x != y
        x, y, w = np.minimum(x[m], y[m]), np.maximum(x[m], y[m]), surf.len[m]
        k, inv = np.unique(x * np.int64(n) + y, return_inverse=True)
        ln = np.bincount(inv.reshape(-1), weights=w, minlength=len(k))
        x, y = k // n, k % n
        a_part = np.zeros(n, dtype=np.int64)
        a_part[atom] = part
        to = np.arange(n)

        def root(i):
            while to[i] != i:
                to[i] = to[to[i]]
                i = to[i]
            return i
        for i, j in zip(x[a_part[x] == a_part[y]].tolist(), y[a_part[x] == a_part[y]].tolist()):
            i, j = root(i), root(j)
            if i != j:
                to[max(i, j)] = min(i, j)
        roots = np.array([root(i) for i in range(n)], dtype=np.int64)
        ids, pid = np.unique(roots, return_inverse=True)
        pid = pid.reshape(-1)
        self.n = len(ids)
        self.face = pid[atom]
        self.label = np.zeros(self.n, dtype=np.int64)
        self.label[pid] = a_part
        A, P = surf.area, surf.mid
        self.area = np.bincount(self.face, weights=A, minlength=self.n)
        self.m1 = np.stack([np.bincount(self.face, weights=A * P[:, i], minlength=self.n) for i in range(3)], 1)
        self.m2 = np.empty((self.n, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                self.m2[:, i, j] = self.m2[:, j, i] = np.bincount(
                    self.face, weights=A * P[:, i] * P[:, j], minlength=self.n)
        self.near = [dict() for _ in range(self.n)]
        for i, j, l in zip(pid[x].tolist(), pid[y].tolist(), ln.tolist()):
            if i != j:
                self.near[i][j] = self.near[i].get(j, 0.0) + l
                self.near[j][i] = self.near[j].get(i, 0.0) + l

    def measure(self, i):
        area = float(self.area[i])
        if area <= 0.0:
            return 0.0, 0.0
        c = self.m1[i] / area
        ev = np.linalg.eigvalsh(self.m2[i] / area - np.outer(c, c))
        mid, long = np.sqrt(np.maximum(12.0 * ev[1:], 0.0))
        size = float(np.sqrt(min(area, long * mid)))
        per = sum(self.near[i].values()) / 1.1
        d = per * per - 16.0 * area
        strip = (per - np.sqrt(d)) / 4.0 if d > 0 else np.sqrt(area)
        return size, float(min(mid, strip))

    def join(self, i, j):
        self.area[j] += self.area[i]
        self.m1[j] += self.m1[i]
        self.m2[j] += self.m2[i]
        self.near[j].pop(i, None)
        for k, l in self.near[i].items():
            if k == j:
                continue
            self.near[k].pop(i, None)
            self.near[k][j] = self.near[k].get(j, 0.0) + l
            self.near[j][k] = self.near[j].get(k, 0.0) + l
        self.near[i] = {}


def too_small(size, width, least, mm=1.0):
    return size < least or width < min(THIN * mm, 0.5 * least)


def join_small(surf, part, least, cell=None, mm=1.0):
    part = np.asarray(part, dtype=np.int64)
    if least <= 0 or not len(part):
        return part, 0, 0
    P = Patches(surf, part, cell)
    heap, stamp = [], [0] * P.n

    def look(i):
        s, w = P.measure(i)
        if too_small(s, w, least, mm):
            heapq.heappush(heap, (s, i, stamp[i]))
    for i in range(P.n):
        look(i)
    to = np.arange(P.n)
    joined = alone = 0
    while heap:
        s, i, t = heapq.heappop(heap)
        if t != stamp[i]:
            continue
        if not P.near[i]:
            alone += 1
            continue
        j = max(P.near[i].items(), key=lambda kv: (kv[1], P.area[kv[0]]))[0]
        P.join(i, j)
        to[i] = j
        stamp[i] += 1
        joined += 1
        for k in [k for k in P.near[j] if P.label[k] == P.label[j]]:
            P.join(k, j)
            to[k] = j
            stamp[k] += 1
        stamp[j] += 1
        look(j)
    while True:
        t = to[to]
        if np.array_equal(t, to):
            break
        to = t
    return P.label[to][P.face], joined, alone
