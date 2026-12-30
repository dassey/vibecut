import math
import os

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _sibling(name):
    if __package__:
        return __import__(__package__ + "." + name, fromlist=[name])
    import importlib.util as ilu
    import sys
    if name in sys.modules:
        return sys.modules[name]
    spec = ilu.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


DEFAULTS = dict(
    clear=0.4,
    bend=15.0,
    widest=5.0,
    vee=False,
    size=1.0,
    wall=1.2,
    ball_max=10.0,
    ball_min=2.5,
    nod=6.0,
)
BED = 0.25
UNDER = 0.8
ROOT = 1.5
SEGS = 64


def lathe(profile, at, segs=SEGS):
    a = np.arange(segs) * (2 * math.pi / segs)
    ring = np.c_[np.cos(a), np.sin(a)]
    mid = profile[1:-1]
    V = [np.array([[0.0, 0.0, profile[0][1]]])]
    V += [np.c_[ring * r, np.full(segs, z)] for r, z in mid]
    V.append(np.array([[0.0, 0.0, profile[-1][1]]]))
    i = np.arange(segs)
    j = (i + 1) % segs
    T = [np.c_[np.zeros(segs, int), 1 + i, 1 + j]]
    for k in range(len(mid) - 1):
        p, q = 1 + k * segs, 1 + (k + 1) * segs
        T += [np.c_[p + i, q + i, q + j], np.c_[p + i, q + j, p + j]]
    p = 1 + (len(mid) - 1) * segs
    T.append(np.c_[p + i, np.full(segs, p + segs), p + j])
    return np.concatenate(V) + np.asarray(at, float), np.concatenate(T)


def _outward(V, T):
    P = V[T] - V.mean(0)
    vol = np.einsum("ij,ij->", P[:, 0], np.cross(P[:, 1], P[:, 2]))
    return (V, T) if vol > 0 else (V, T[:, ::-1].copy())


def loft(A, B, quads):
    n = len(A)
    V = np.concatenate([A, B]).astype(float)
    T = []
    for q in quads:
        for k in range(1, len(q) - 1):
            T += [(q[0], q[k + 1], q[k]), (n + q[0], n + q[k], n + q[k + 1])]
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, n + j), (i, n + j, n + i)]
    return _outward(V, np.array(T))


def _mouth(R, rn, c, th):
    lo, hi = 0.0, R + c
    for _ in range(40):
        x = 0.5 * (lo + hi)
        if math.sqrt(max(0.0, (R + c) ** 2 - x * x)) > rn / math.cos(th) + x * math.tan(th) + c:
            lo = x
        else:
            hi = x
    return lo, rn / math.cos(th) + lo * math.tan(th) + c


def numbers(R, half, o):
    c = o["clear"]
    rn = max(0.42 * R, 1.2)
    lip = max(0.8, 0.12 * R)

    def at(th):
        xm, a = _mouth(R, rn, c, th)
        d = xm + lip
        if o["vee"]:
            tilt = math.tan(th * 0.5)
            return a, d + a * tilt, 1.2, tilt
        w = (d + half * math.sin(th)) / math.cos(th) - d + 0.3
        return a, d, max(w, 1.0), 0.0

    th = math.radians(o["bend"])
    keep = 0.12 * R + 0.2
    if at(th)[0] > R - keep or (not o["vee"] and at(th)[2] > o["widest"]):
        lo, hi = 0.0, th
        for _ in range(30):
            th = 0.5 * (lo + hi)
            a, _d, w, _t = at(th)
            if a > R - keep or (not o["vee"] and w > o["widest"]):
                hi = th
            else:
                lo = th
        th = lo
    a, d, w, tilt = at(th)
    if a > R - keep or th < math.radians(2.0):
        return None
    base = max(0.45 * R, 1.5)
    return dict(R=R, clear=c, neck=rn, bend=math.degrees(th), mouth=a, face=d, gap=w, tilt=tilt,
                pivot=0.5 * w + d, base=base, flat=min(0.35 * R, 2.5), half=half,
                low=math.sqrt(2) * R - base,
                roof=math.sqrt(2) * (R + c) - min(0.35 * R, 2.5),
                nod=math.tan(math.radians(o["nod"])))


def reach(n, wall):
    return 0.5 * n["gap"] + ROOT, n["pivot"] + n["R"] + n["clear"] + wall


def _arc(R, z):
    a = np.radians(np.linspace(45, -45, 15))
    return [(R * math.cos(t), z + R * math.sin(t)) for t in a]


def _z_floor(n, j):
    return j["z"] - math.sqrt(2) * n["R"] + 0.8


def solids(j):
    n = j["n"]
    R, c, z, bed = n["R"], n["clear"], j["z"], j["bed"]
    Rc, x = R + c, n["pivot"]
    on_bed = j["on_bed"]
    end = (n["base"] + math.sqrt(2) * c - UNDER, bed - UNDER) if on_bed else (0.8, _z_floor(n, j) - c)
    if not on_bed:
        end = (max(0.4, math.sqrt(2) * Rc - (z - end[1])), end[1])
    top = z + n["roof"]
    room = lathe([(0, top), (n["flat"], top)] + _arc(Rc, z) + [end, (0, end[1])], (x, 0, 0))
    dome = [(R * math.sin(t), z + R * math.cos(t)) for t in np.radians(np.linspace(5, 40, 8))]
    if on_bed:
        foot = (n["base"] - UNDER - 0.4, bed - UNDER - 0.4)
    else:
        foot = (0.8, _z_floor(n, j))
    ball = lathe([(0, z + R)] + dome + _arc(R, z) + [foot, (0, foot[1])], (x, 0, 0))
    rn = n["neck"]
    if on_bed:
        lo = bed - UNDER - 0.4
        sec = [(-rn, lo), (rn, lo), (rn, z + rn), (-rn, z + rn)]
    else:
        sec = [(0, z - 1.6 * rn), (rn, z - 0.6 * rn), (rn, z + rn), (-rn, z + rn), (-rn, z - 0.6 * rn)]
    s0 = -0.5 * n["gap"] - n["half"] * n["tilt"] - 2.0
    neck = loft([(s0, y, h) for y, h in sec], [(x, y, h) for y, h in sec], [list(range(len(sec)))])
    th = math.radians(n["bend"])

    def opening(back):
        half = rn / math.cos(th) + back * math.tan(th) + c
        lo = bed - UNDER if on_bed else z - 1.6 * rn - c - back * n["nod"]
        hi = z + rn + c + back * n["nod"]
        ridge = min(1.5, 0.5 * half)
        return [(x - back, y, h) for y, h in ((-half, lo), (half, lo), (half, hi), (ridge, hi + half - ridge),
                                               (-ridge, hi + half - ridge), (-half, hi))]
    mouth = loft(opening(0.0), opening(x), [list(range(6))])
    y0, y1 = j["y0"], j["y1"]
    w, t = 0.5 * n["gap"], n["tilt"]
    if t:
        flat = [(-w, 0), (-w + y0 * t, y0), (w - y0 * t, y0), (w, 0), (w + y1 * t, y1), (-w - y1 * t, y1)]
        parts = [[0, 1, 2, 3], [0, 3, 4, 5]]
    else:
        flat = [(-w, y0), (w, y0), (w, y1), (-w, y1)]
        parts = [[0, 1, 2, 3]]
    slab = loft([(s, y, j["z0"]) for s, y in flat], [(s, y, j["z1"]) for s, y in flat], parts)
    return [("+",) + slab, ("+",) + room, ("+",) + mouth, ("-",) + ball, ("-",) + neck]


def gap(j, bench):
    return bench.make([(s, v, t) for s, v, t in solids(j)])


def to_world(j, P):
    ca, sa = math.cos(j["yaw"]), math.sin(j["yaw"])
    P = np.asarray(P, float).reshape(-1, 3)
    return np.c_[j["x"] + ca * P[:, 0] - sa * P[:, 1], j["y"] + sa * P[:, 0] + ca * P[:, 1], P[:, 2]]


def thin_out(V, T, cells=260):
    h = float((V.max(0) - V.min(0)).max()) / cells
    key = np.floor((V - V.min(0)) / h).astype(np.int64)
    key = (key[:, 0] * 4096 + key[:, 1]) * 4096 + key[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n)
    P = np.stack([np.bincount(inv, weights=V[:, k], minlength=n) / cnt for k in range(3)], 1)
    t = inv[T]
    return P, t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]


class Model:

    def __init__(self, V, T):
        ps = _sibling("partseam")
        self._comp = ps._components
        self.V, self.T = V, T
        self.bed = float(V[:, 2].min())
        self.P, self.F = thin_out(V, T) if len(T) > 60000 else (V, T)
        self.P, self.F = self._weld(self.P, self.F)
        if len(self.F) < 20000:
            P, F, _ = _sibling("partscan").refine(self.P, self.F, float((V.max(0) - V.min(0)).max()) / 60, 60000)
            self.P, self.F = P.astype(float), F
        self.tree = BVHTree.FromPolygons(self.P.tolist(), self.F.tolist(), all_triangles=True)
        self.size = V.max(0) - V.min(0)
        self._way = None

    @staticmethod
    def _weld(V, T):
        k = np.round(V / (float((V.max(0) - V.min(0)).max()) * 1e-6)).astype(np.int64)
        _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
        t = inv.reshape(-1)[T]
        return V[first], t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]

    def inside(self, p):
        votes = 0
        for d in (Vector((0.013, 0.021, 1.0)), Vector((0.31, 0.95, 0.017)), Vector((-0.93, 0.36, 0.05))):
            d = d.normalized()
            o, net = Vector(p), 0
            for _ in range(64):
                hit, no, _i, dist = self.tree.ray_cast(o, d)
                if hit is None:
                    break
                net += 1 if no.dot(d) > 0 else -1
                o = hit + d * 1e-4
            votes += net > 0
        return votes >= 2

    def underside(self, x, y):
        hit = self.tree.ray_cast(Vector((x, y, self.bed - 1.0)), Vector((0, 0, 1)))[0]
        return math.inf if hit is None else hit.z

    def section(self, x, y, yaw):
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        v = np.array([-u[1], u[0], 0.0])
        o = np.array([x, y, 0.0])
        s = (self.P - o) @ u
        s = np.where(np.abs(s) < 1e-9, 1e-9, s)
        up = s[self.F] > 0
        k = up.sum(1)
        m = np.flatnonzero((k == 1) | (k == 2))
        if len(m) < 3:
            return None
        f, up = self.F[m], up[m]
        lone = np.where(k[m] == 1, up.argmax(1), (~up).argmax(1))
        r = np.arange(len(m))
        a, b, c = f[r, lone], f[r, (lone + 1) % 3], f[r, (lone + 2) % 3]

        def cross(i, j):
            t = s[i] / (s[i] - s[j])
            q = self.P[i] + (self.P[j] - self.P[i]) * t[:, None] - o
            return np.c_[q @ v, q[:, 2]]
        p, q = cross(a, b), cross(a, c)
        flip = k[m] == 2
        p, q = np.where(flip[:, None], q, p), np.where(flip[:, None], p, q)
        n = len(self.P)
        ids = np.concatenate([np.minimum(a, b) * n + np.maximum(a, b), np.minimum(a, c) * n + np.maximum(a, c)])
        _, ids = np.unique(ids, return_inverse=True)
        ids = ids.reshape(-1)
        lab = self._comp(int(ids.max()) + 1, ids[:len(m)], ids[len(m):])[ids[:len(m)]]
        _, lab = np.unique(lab, return_inverse=True)
        nc = int(lab.max()) + 1
        area = 0.5 * np.bincount(lab, weights=p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0], minlength=nc)
        lo, hi = np.full((nc, 2), np.inf), np.full((nc, 2), -np.inf)
        for w in (p, q):
            np.minimum.at(lo, lab, w)
            np.maximum.at(hi, lab, w)
        area = np.abs(area)
        big = area > 0.02 * area.max()
        off = np.maximum(0, np.maximum(lo[:, 0], -hi[:, 0]))
        off = np.where(big, off - 1e-6 * area, np.inf)
        main = int(np.argmin(off))
        in_it = np.zeros(nc, bool)
        in_it[main] = True
        while True:
            a0, a1 = lo[in_it].min(0) - 0.3, hi[in_it].max(0) + 0.3
            hit = (lo <= a1).all(1) & (hi >= a0).all(1)
            if (hit <= in_it).all():
                break
            in_it |= hit
        w = lab == main
        seg = 0.5 * (p[w] + q[w])
        ln = p[w, 0] * q[w, 1] - p[w, 1] * q[w, 0]
        ymid = 0.5 * (lo[main, 0] + hi[main, 0])
        if abs(ln.sum()) > 1e-9:
            c = float((seg[:, 0] * ln).sum() / ln.sum() * 2 / 3)
            if lo[main, 0] < c < hi[main, 0]:
                ymid = c
        return dict(area=float(area[in_it].sum()), y0=float(lo[main, 0]), y1=float(hi[main, 0]),
                    z0=float(lo[main, 1]), z1=float(hi[main, 1]), mid=float(ymid),
                    all=(float(a0[0]), float(a1[0]), float(a0[1]), float(a1[1])))

    def straightest(self, x, y, yaw, swing=30.0, step=10.0):
        best = None
        for d in np.arange(-swing, swing + 0.1, step):
            s = self.section(x, y, yaw + math.radians(d))
            if s and (best is None or s["area"] * (1 + abs(d) * 3e-3) < best[0]):
                best = (s["area"] * (1 + abs(d) * 3e-3), yaw + math.radians(d))
        if best is None:
            return None
        a = best[1]
        for d in (-step * 0.5, step * 0.5):
            s = self.section(x, y, a + math.radians(d))
            if s and s["area"] < best[0]:
                best = (s["area"], a + math.radians(d))
        a = best[1]
        s = self.section(x, y, a)
        x, y = x - math.sin(a) * s["mid"], y + math.cos(a) * s["mid"]
        s = self.section(x, y, a)
        return None if s is None else (x, y, a, s)

    def way(self, count=56):
        if self._way is not None:
            return self._way
        P, F = self.P, self.F
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        body = self._comp(len(P), e[:, 0], e[:, 1])
        ids, cnt = np.unique(body[F[:, 0]], return_counts=True)
        home = np.flatnonzero(body == ids[cnt.argmax()])
        a = home[np.argmax(P[home] @ np.array([1.0, 0.3, 0.0]))]
        g = _Graph(P, e)
        a = g.farthest(a)[0]
        end, dist = g.farthest(a)
        L = dist[end]
        path = g.back(end)
        out, band = [], L / count
        for i in range(1, count):
            t = L * i / count
            at = path[int(np.argmin(np.abs(dist[path] - t)))]
            near = np.abs(dist - t) < band
            ee = e[near[e[:, 0]] & near[e[:, 1]]]
            c = self._comp(len(P), ee[:, 0], ee[:, 1])
            m = near & (c == c[at])
            q = P[m]
            out.append(0.5 * (q[:, :2].min(0) + q[:, :2].max(0)) if m.sum() > 3 else P[at, :2])
        C = np.array(out)
        for _ in range(3):
            C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
        D = np.gradient(C, axis=0)
        D = np.array([D[max(0, i - 2):i + 3].sum(0) for i in range(len(D))])
        run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        first = float(np.linalg.norm(P[a, :2] - C[0]))
        self._way = [(C[i, 0], C[i, 1], math.atan2(D[i, 1], D[i, 0]), first + run[i]) for i in range(len(C))]
        self.long = first + float(run[-1]) + float(np.linalg.norm(P[end, :2] - C[-1]))
        return self._way

    def fits(self, j, wall):
        n = j["n"]
        R, c, z = n["R"] + n["clear"] + wall, n["clear"], j["z"]
        x = n["pivot"]
        q = math.sqrt(0.5)
        top = z + n["roof"] + wall
        a0 = -0.5 * n["gap"] - n["neck"] * n["tilt"] - ROOT
        pts = [(x, 0, top), (x + n["flat"], 0, top - 0.2), (x, n["flat"], top - 0.2), (x, -n["flat"], top - 0.2),
               (a0, n["neck"], z), (a0, -n["neck"], z), (a0, 0, z + n["neck"] + 0.6)]
        lows = [z, z + q * R]
        lows += [max(j["bed"] + 0.6, z - q * R)]
        for h in lows:
            r = math.sqrt(max(0.0, R * R - (h - z) ** 2))
            for t in range(-90, 91, 30):
                s = x + r * math.cos(math.radians(t))
                pts.append((s, r * math.sin(math.radians(t)), h))
        for y in (-1, 1):
            pts.append((0.5 * n["gap"] + abs(n["mouth"] * n["tilt"]) + 0.4, y * (n["mouth"] + wall + 0.4), z))
        if not j["on_bed"]:
            zf = _z_floor(n, j) - c - wall
            pts += [(x, 0, zf), (x + 1.0, 0, zf), (a0, 0, z - 1.6 * n["neck"])]
        elif any(self.underside(*to_world(j, p)[0, :2]) > j["bed"] + BED
                 for p in [(x, 0, 0), (a0, 0, 0)] + [(x + n["base"] * math.cos(t), n["base"] * math.sin(t), 0)
                                                       for t in np.arange(6) * math.pi / 3]):
            return False
        return all(self.inside(p) for p in to_world(j, pts))

    def joint(self, x, y, yaw, o, s=None, room=None, most=None):
        s = s or self.section(x, y, yaw)
        if s is None:
            return None
        o = dict(DEFAULTS, **o)
        half = max(-s["y0"], s["y1"])
        least = min(-s["y0"], s["y1"])
        R = min(o["ball_max"], least - o["clear"] - o["wall"], (s["z1"] - s["z0"]) * 0.55)
        if most:
            R = min(R, most)
        if R < o["ball_min"]:
            return None
        got = [self._biggest(x, y, yaw, o, s, half, R, room, on_bed) for on_bed in (True, False)]
        j = got[0] if got[0] and (not got[1] or got[0]["n"]["R"] > 0.5 * got[1]["n"]["R"]) else got[1]
        if j and o["size"] < 1.0:
            j = self._biggest(x, y, yaw, o, s, half, max(o["ball_min"], j["n"]["R"] * o["size"]), room,
                              j["on_bed"]) or j
        if j:
            self._slice(j)
        return j

    def _biggest(self, x, y, yaw, o, s, half, R, room, on_bed):
        if on_bed and s["z0"] > self.bed + BED:
            return None
        while R >= o["ball_min"]:
            n = numbers(R, half, o)
            if n and (room is None or reach(n, o["wall"])[1] <= room):
                j = dict(x=x, y=y, yaw=yaw, n=n, bed=self.bed, on_bed=on_bed)
                if on_bed:
                    spots = [self.bed + n["low"]]
                else:
                    b = s["z0"] + math.sqrt(2) * R - 0.7 + o["clear"] + o["wall"]
                    t = s["z1"] - n["roof"] - o["wall"] - 0.1
                    spots = np.linspace(b, t, 4) if t > b else []
                for z in spots:
                    j["z"] = float(z)
                    if self.fits(j, o["wall"]):
                        return j
            R *= 0.94
        return None

    def _slice(self, j):
        n = j["n"]
        w = 0.5 * n["gap"] + max(abs(n["half"] * n["tilt"]), 0.0)
        ca, sa = math.cos(j["yaw"]), math.sin(j["yaw"])
        B = []
        for d in np.linspace(-w, w, 5):
            s = self.section(j["x"] + ca * d, j["y"] + sa * d, j["yaw"])
            if s:
                B.append(s["all"])
        B = np.array(B)
        m = 0.6 + 0.002 * float(self.size.max())
        j.update(y0=float(min(B[:, 0].min(), 0) - m), y1=float(max(B[:, 1].max(), 0) + m),
                 z0=float(B[:, 2].min() - UNDER - m), z1=float(B[:, 3].max() + m))
        if j["z0"] < self.bed:
            j["z0"] = self.bed - UNDER

    def click(self, x, y, o):
        best = None
        for a in range(0, 180, 45):
            r = self.straightest(x, y, math.radians(a), 22.5, 7.5)
            if r and (best is None or r[3]["area"] < best[3]["area"]):
                best = r
        if best is None:
            return None
        x, y, a, s = best
        two = [self.joint(x, y, a, o, s), self.joint(x, y, a + math.pi, o)]
        two = [j for j in two if j]
        return max(two, key=lambda j: (j["on_bed"], j["n"]["R"])) if two else None

    def spots(self, o):
        o = dict(DEFAULTS, **o)
        out = []
        for x, y, a, run in self.way():
            r = self.straightest(x, y, a)
            if r is None:
                continue
            if math.hypot(r[0] - x, r[1] - y) > 0.35 * (r[3]["y1"] - r[3]["y0"]) + 2:
                continue
            j = self.joint(r[0], r[1], r[2], o, r[3])
            q = r[3]
            could = min(o["ball_max"], q["mid"] - q["y0"], q["y1"] - q["mid"], 0.55 * (q["z1"] - q["z0"]))
            if j and j["n"]["R"] > 0.6 * could * o["size"]:
                out.append((run, j, r[3]["area"]))
        return out


def clash(a, b, wall, share=1.0):
    def shape(j):
        n = j["n"]
        r = share * (n["R"] + n["clear"])
        t = np.arange(16) * (math.pi / 8)
        x = 0.5 * n["gap"] + share * (n["pivot"] - 0.5 * n["gap"])
        ring = np.c_[x + r * np.cos(t), r * np.sin(t), 0 * t]
        y = np.linspace(j["y0"], j["y1"], 40)
        w = 0.5 * n["gap"] + np.abs(y) * n["tilt"]
        root = -0.5 * n["gap"] - n["neck"] * n["tilt"] - ROOT
        ring = np.r_[ring, [(root, -n["neck"], 0), (root, 0, 0), (root, n["neck"], 0)]]
        return np.r_[ring, np.c_[-w, y, 0 * y], np.c_[w, y, 0 * y]], x, r

    def into(P, j, x, r):
        ca, sa = math.cos(j["yaw"]), math.sin(j["yaw"])
        d = P - (j["x"], j["y"], 0)
        u, v = d[:, 0] * ca + d[:, 1] * sa, d[:, 1] * ca - d[:, 0] * sa
        n = j["n"]
        slab = (np.abs(u) < 0.5 * n["gap"] + np.abs(v) * n["tilt"] + wall) & (v > j["y0"]) & (v < j["y1"])
        return bool((slab | (np.hypot(u - x, v) < r + wall)).any())
    if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > sum(
            max(-j["y0"], j["y1"]) + j["n"]["pivot"] + j["n"]["R"] + 3 for j in (a, b)):
        return False
    (P, xa, ra), (Q, xb, rb) = shape(a), shape(b)
    return into(to_world(a, P), b, xb, rb) or into(to_world(b, Q), a, xa, ra)


def suggest(spots, o):
    if not spots:
        return 0
    wide = np.median([2 * j["n"]["half"] for _r, j, _a in spots])
    need = np.median([sum(reach(j["n"], DEFAULTS["wall"])) for _r, j, _a in spots])
    span = spots[-1][0] - spots[0][0]
    return int(np.clip(round(span / max(1.15 * need, 0.75 * wide)), 1, 12))


def place(model, spots, count, o):
    o = dict(DEFAULTS, **o)
    if not spots:
        return []
    small = []
    for run, j, area in spots:
        n = numbers(max(o["ball_min"], 0.62 * j["n"]["R"]), j["n"]["half"], o) or j["n"]
        small.append(reach(n, o["wall"]))
    at = np.array([s[0] for s in spots])
    area = np.array([s[2] for s in spots])
    calm = np.array([np.median(area[np.abs(at - t) < 0.12 * model.long + 1e-6]) for t in at])
    R = np.array([s[1]["n"]["R"] for s in spots])
    air = np.array([not s[1]["on_bed"] for s in spots])
    way = {round(p[3], 6): p[2] for p in model.way()}
    skew = np.array([abs(math.degrees(math.remainder(s[1]["yaw"] - way.get(round(s[0], 6), s[1]["yaw"]), 2 * math.pi)))
                     for s in spots])
    free = {}

    def apart(q, i):
        if (q, i) not in free:
            free[q, i] = at[i] - at[q] > small[q][1] + small[i][0] and not clash(
                spots[q][1], spots[i][1], o["wall"], 0.62)
        return free[q, i]
    own = 0.02 * skew + 0.6 * np.clip(area / calm - 1, -0.5, 2) + 0.5 * (1 - R / R.max()) + 0.8 * air
    for k in range(min(count, len(spots)), 0, -1):
        step = model.long / (k + 1)
        cost = own + 0.5 * ((at - step) / step) ** 2
        back = []
        for _ in range(k - 1):
            new, frm = np.full(len(at), np.inf), np.full(len(at), -1)
            for i in range(len(at)):
                d = at[i] - at[:i]
                ok = np.array([apart(q, i) for q in range(i)], bool)
                if ok.any():
                    c = np.where(ok, cost[:i] + ((d - step) / step) ** 2, np.inf)
                    frm[i] = int(np.argmin(c))
                    new[i] = c[frm[i]] + own[i]
            cost = new
            back.append(frm)
        cost = cost + 0.5 * ((model.long - at - step) / step) ** 2
        i = int(np.argmin(cost))
        if not np.isfinite(cost[i]):
            continue
        pick = [i]
        for frm in reversed(back):
            pick.append(int(frm[pick[-1]]))
        pick = pick[::-1]
        out = []
        for q, i in enumerate(pick):
            j = spots[i][1]
            if q + 1 < len(pick):
                nxt = spots[pick[q + 1]][1]
                room = at[pick[q + 1]] - at[i] - reach(nxt["n"], o["wall"])[0]
                if reach(j["n"], o["wall"])[1] > room:
                    j = model.joint(j["x"], j["y"], j["yaw"], dict(o, size=1.0), None, room, j["n"]["R"])
            if j is None:
                break
            for _ in range(8):
                hit = [q for q in out if clash(q, j, 0.8 * o["wall"])]
                if not hit:
                    break
                q = hit[-1]
                less = model.joint(q["x"], q["y"], q["yaw"], dict(o, size=1.0), None, None, 0.9 * q["n"]["R"])
                if less is None:
                    break
                out[out.index(q)] = less
            if any(clash(q, j, 0.5 * o["wall"]) for q in out):
                break
            out.append(j)
        if len(out) == k:
            return out
    return []


class _Graph:
    def __init__(self, P, e):
        e = np.concatenate([e, e[:, ::-1]])
        e = e[np.argsort(e[:, 0], kind="stable")]
        self.n = len(P)
        self.at = np.searchsorted(e[:, 0], np.arange(self.n + 1)).tolist()
        self.to = e[:, 1].tolist()
        self.ln = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1).tolist()

    def farthest(self, a):
        import heapq
        inf = float("inf")
        d = [inf] * self.n
        self.frm = [-1] * self.n
        d[a] = 0.0
        h = [(0.0, int(a))]
        last = int(a)
        while h:
            t, i = heapq.heappop(h)
            if t > d[i]:
                continue
            last = i
            for k in range(self.at[i], self.at[i + 1]):
                q, s = self.to[k], t + self.ln[k]
                if s < d[q]:
                    d[q] = s
                    self.frm[q] = i
                    heapq.heappush(h, (s, q))
        return last, np.array(d)

    def back(self, end):
        out = [int(end)]
        while self.frm[out[-1]] >= 0:
            out.append(self.frm[out[-1]])
        return np.array(out)


def sides(V, T, seg, joints):
    tree = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    out = []
    for j in joints:
        n = j["n"]
        pts = to_world(j, [(n["pivot"], 0, j["z"] + n["R"]), (n["pivot"], 0, j["z"] + n["roof"])])
        out.append(tuple(int(seg[tree.find_nearest(Vector(p))[2]]) for p in pts))
    return out


def turn(P, j, deg):
    a = math.radians(deg)
    c = to_world(j, [(j["n"]["pivot"], 0, 0)])[0]
    Q = P - c
    return np.c_[Q[:, 0] * math.cos(a) - Q[:, 1] * math.sin(a), Q[:, 0] * math.sin(a) + Q[:, 1] * math.cos(a),
                 Q[:, 2]] + c


class Pair:

    def __init__(self, V, T, seg, j, ab):
        n = j["n"]
        c = to_world(j, [(n["pivot"], 0, j["z"])])[0]
        far = 1.3 * n["half"] + n["pivot"] + 2 * n["R"] + n["gap"]
        near = np.linalg.norm(V[T].mean(1)[:, :2] - c[:2], axis=1) < far
        self.j = j
        self.A, self.Ta = V, T[near & (seg == ab[0])]
        self.tree = BVHTree.FromPolygons(V.tolist(), T[near & (seg == ab[1])].tolist(), all_triangles=True)
        used, t = np.unique(self.Ta, return_inverse=True)
        self.A, self.Ta = V[used], t.reshape(-1, 3)

    def touches(self, P):
        return bool(self.tree.overlap(BVHTree.FromPolygons(P.tolist(), self.Ta.tolist(), all_triangles=True)))

    def bend(self, most=45.0):
        out = []
        for way in (1, -1):
            lo, hi = 0.0, None
            for d in np.arange(2.0, most + 0.1, 2.0):
                if self.touches(turn(self.A, self.j, way * d)):
                    hi = d
                    break
                lo = d
            if hi is not None:
                for _ in range(3):
                    m = 0.5 * (lo + hi)
                    lo, hi = (lo, m) if self.touches(turn(self.A, self.j, way * m)) else (m, hi)
            out.append(float(lo))
        return out

    def held(self):
        u = np.array([math.cos(self.j["yaw"]), math.sin(self.j["yaw"]), 0.0])
        c = self.j["n"]["clear"]
        for d in (-u, np.array([0, 0, 1.0]), np.array([0, 0, -1.0])):
            if not any(self.touches(self.A + d * k * c) for k in (1.5, 2.0, 2.5, 3.0)):
                return False
        return True

    def nearest(self):
        n = self.j["n"]
        c = to_world(self.j, [(n["pivot"], 0, self.j["z"])])[0]
        P = self.A[np.linalg.norm(self.A - c, axis=1) < 2 * n["R"] + n["gap"]]
        d = [self.tree.find_nearest(Vector(p))[3] for p in P.tolist()]
        return min((x for x in d if x is not None), default=1e9)
