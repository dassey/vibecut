import math

import numpy as np

KINDS = ("PEG", "STUD", "DOWEL", "MAGNET", "BALL", "SNAP", "CLICK", "CLIP", "HINGE", "DOVETAIL")
NAMES = {
    "PEG": ("peg", "pegs"), "STUD": ("stud", "studs"), "DOWEL": ("loose pin", "loose pins"),
    "MAGNET": ("magnet pair", "magnet pairs"), "BALL": ("ball joint", "ball joints"),
    "SNAP": ("snap pivot", "snap pivots"), "CLICK": ("click pivot", "click pivots"),
    "CLIP": ("snap clip", "snap clips"), "HINGE": ("hinge", "hinges"),
    "DOVETAIL": ("dovetail", "dovetails"),
}
STRAIN = 0.02

DEFAULTS = dict(
    mm=1.0, clearance=0.15, wall=1.2, fit_gap=0.15,
    peg_fill=0.4, peg_min_r=0.75, peg_max_r=5.0, peg_len=1.2, segs=32, peg_on="small",
    magnet_r=3.0, magnet_h=2.0,
    ball_snap=0.05, ball_min_r=1.25,
    hinge_axis="AUTO",
    hinge_bend=60.0,
    hinge_way="BOTH",
    connector="NONE",
    feet=False,
    fallback=True,
)


def volume(V, T):
    o = V[T[0, 0]]
    a, b, c = V[T[:, 0]] - o, V[T[:, 1]] - o, V[T[:, 2]] - o
    return float((a * np.cross(b, c)).sum() / 6.0)


def loft(rings, lo=None, hi=None):
    rings = [np.asarray(r, dtype=np.float64) for r in rings]
    k, n = len(rings[0]), len(rings)
    lo = rings[0].mean(0) if lo is None else np.asarray(lo, dtype=np.float64)
    hi = rings[-1].mean(0) if hi is None else np.asarray(hi, dtype=np.float64)
    V = np.concatenate(rings + [lo[None], hi[None]])
    i = np.arange(k)
    j = np.roll(i, -1)
    T = []
    for r in range(n - 1):
        a, b, c, d = r * k + i, r * k + j, (r + 1) * k + j, (r + 1) * k + i
        T += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    T.append(np.stack([j, i, np.full(k, n * k)], 1))
    T.append(np.stack([(n - 1) * k + i, (n - 1) * k + j, np.full(k, n * k + 1)], 1))
    T = np.concatenate(T)
    if volume(V, T) < 0:
        T = T[:, ::-1].copy()
    return V, T


def lathe(prof, segs=32, phase=0.0):
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False) + phase
    c, s = np.cos(a), np.sin(a)
    rings = [np.stack([r * c, r * s, np.full(segs, z)], 1) for r, z in prof]
    return loft(rings, (0, 0, prof[0][1]), (0, 0, prof[-1][1]))


def prism(poly, lo, hi, axis, centre):
    poly, c = np.asarray(poly, dtype=np.float64), centre

    def at(t, p):
        p = np.atleast_2d(p)
        f = np.full(len(p), t)
        return np.stack([f, p[:, 0], p[:, 1]] if axis == "x" else [p[:, 0], f, p[:, 1]], 1)

    return loft([at(lo, poly), at(hi, poly)], at(lo, c)[0], at(hi, c)[0])


def box(lo, hi):
    return prism([(lo[1], lo[2]), (hi[1], lo[2]), (hi[1], hi[2]), (lo[1], hi[2])], lo[0], hi[0], "x",
                 (0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])))


def rod(r, x0, x1, z=0.0, segs=32, cham=0.0):
    prof = [(r - cham, x0), (r, x0 + cham), (r, x1 - cham), (r - cham, x1)] if cham else [(r, x0), (r, x1)]
    V, T = lathe(prof, segs)
    return np.stack([V[:, 2], V[:, 0], V[:, 1] + z], 1), T


def moved(solid, M, c):
    flip = np.linalg.det(M) < 0
    return [(s, V @ M.T + c, T[:, ::-1] if flip else T) for s, V, T in solid]


def cloud(solid, step):
    out = []
    for _, V, T in solid:
        A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        far = np.maximum(np.linalg.norm(B - A, axis=1), np.maximum(
            np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)))
        n = np.clip(np.ceil(far / step), 1, 40).astype(int)
        for k in np.unique(n).tolist():
            m = n == k
            u, v = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
            ok = u + v <= k
            u, v = u[ok] / k, v[ok] / k
            out.append((A[m][:, None] * (1 - u - v)[None, :, None] + B[m][:, None] * u[None, :, None]
                        + C[m][:, None] * v[None, :, None]).reshape(-1, 3))
    P = np.concatenate(out)
    return P[np.unique(np.round(P / (0.6 * step)).astype(np.int64), axis=0, return_index=True)[1]]


class Spot:

    def __init__(self, R, za, zb, gap, reach=None, exit_=None, zm=None):
        self.R, self.za, self.zb, self.gap = R, za, zb, gap
        self.reach = reach or (R, R, R)
        self.exit = exit_ or (lambda way: R)
        self.zm = 0.5 * (za + zb) if zm is None else zm


class Joint:
    def __init__(self, kind, size, foot, add_a=(), cut_a=(), add_b=(), cut_b=(), loose=(),
                 deep_a=(), deep_b=(), root=()):
        self.kind, self.size, self.foot = kind, size, foot
        self.add_a, self.cut_a, self.add_b, self.cut_b = list(add_a), list(cut_a), list(add_b), list(cut_b)
        self.loose = list(loose)
        self.deep_a, self.deep_b, self.root = list(deep_a), list(deep_b), list(root)


def _size(s, o, k, least):
    r = k * min(s.R * o["peg_fill"], o["peg_max_r"], s.R - 2 * o["clearance"] - o["wall"])
    return r if r >= least else None


def _peg(s, o, k, ls, stub=False):
    mm, cl, n = o["mm"], o["clearance"], int(o["segs"])
    r = _size(s, o, k, o["peg_min_r"])
    if r is None:
        return None
    L = 2 * r * (min(o["peg_len"], 0.5) if stub else o["peg_len"]) * ls
    if L < max(0.8 * r, mm):
        if ls < 1:
            return None
        L = max(0.8 * r, mm)
    ph = math.pi / n if n < 12 else 0.0
    ch = min(0.12 * r, 0.5 * mm)
    m = min(0.4 * mm, 0.25 * r)
    rs = r + cl / math.cos(math.pi / n)
    top, low = s.zb + L, s.za - 1.2 * mm
    plug = ("+",) + lathe([(r, low), (r, top - ch), (r - ch, top)], n, ph)
    hole = ("+",) + lathe([(rs + m, s.za - mm), (rs + m, s.zb), (rs, s.zb + m), (rs, top + cl + 0.15 * mm)], n, ph)
    return Joint("STUD" if stub else "PEG", 2 * r, rs + m, add_a=[plug], cut_b=[hole], deep_b=[hole],
                 root=[("+",) + lathe([(r, low), (r, s.za)], n, ph)])


def _stud(s, o, k, ls):
    return _peg(s, o, k, ls, True)


def _dowel(s, o, k, ls):
    mm, cl, n = o["mm"], o["clearance"], int(o["segs"])
    r = _size(s, o, k, o["peg_min_r"])
    if r is None:
        return None
    L = r * o["peg_len"] * ls
    if L < max(0.6 * r, 0.8 * mm):
        if ls < 1:
            return None
        L = max(0.6 * r, 0.8 * mm)
    ph = math.pi / n if n < 12 else 0.0
    m = min(0.4 * mm, 0.25 * r)
    rs, end = r + cl / math.cos(math.pi / n), cl + 0.1 * mm
    up = ("+",) + lathe([(rs + m, s.za - mm), (rs + m, s.zb), (rs, s.zb + m), (rs, s.zb + L + end)], n, ph)
    dn = ("+",) + lathe([(rs, s.za - L - end), (rs, s.za - m), (rs + m, s.za), (rs + m, s.zb + mm)], n, ph)
    ch = min(0.15 * r, 0.5 * mm)
    lo, hi = s.za - L, s.zb + L
    pin = ("+",) + lathe([(r - ch, lo), (r, lo + ch), (r, hi - ch), (r - ch, hi)], n, ph)
    return Joint("DOWEL", 2 * r, rs + m, cut_a=[dn], cut_b=[up], loose=[([pin], (0, 0, 1))],
                 deep_a=[dn], deep_b=[up])


def _magnet(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    r, h = o["magnet_r"] + cl, o["magnet_h"] + cl
    if k < 1 or ls < 1 or r > s.R - o["wall"]:
        return None
    up = ("+",) + lathe([(r, s.za - mm), (r, s.zb + h)], 48)
    dn = ("+",) + lathe([(r, s.za - h), (r, s.zb + mm)], 48)
    return Joint("MAGNET", 2 * o["magnet_r"], r, cut_a=[dn], cut_b=[up], deep_a=[dn], deep_b=[up])


def _ball(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    r = _size(s, o, k, max(o["peg_min_r"], o["ball_min_r"]))
    if r is None or ls < 1:
        return None
    rc = r + cl
    ro = min(r * (1.0 - o["ball_snap"]), rc * 0.999)
    zc = min(math.sqrt(max(rc * rc - ro * ro, 0.0)), 0.95 * r)

    def arc(rad):
        a = np.linspace(-math.asin(min(1.0, zc / rad)), math.pi / 2, 15)[:-1]
        return [(float(rad * math.cos(t)), float(s.zb + zc + rad * math.sin(t))) for t in a]

    ball, room = arc(r), arc(rc)
    plug = ("+",) + lathe([(ball[0][0], s.za - 1.2 * mm)] + ball, 48)
    hole = ("+",) + lathe([(room[0][0], s.za - mm)] + room, 48)
    return Joint("BALL", 2 * r, rc, add_a=[plug], cut_b=[hole], deep_b=[hole],
                 root=[("+",) + lathe([(ball[0][0], s.za - 1.2 * mm), (ball[0][0], s.za)], 48)])


def _arm(thick, mm, ls):
    barb = min(max(0.16 * thick, 0.25 * mm), 0.5 * mm)
    return barb, math.sqrt(1.5 * thick * barb / STRAIN) * ls


def _post(r, z0, za, o, ls):
    mm, cl = o["mm"], o["clearance"]
    barb = min(max(0.1 * r, 0.25 * mm), 0.45 * mm)
    slot = max(2 * barb + 0.25 * mm, 0.8 * mm)
    L = math.sqrt(1.5 * (r - 0.5 * slot) * barb / STRAIN) * ls
    land, tip = 0.3 * mm, 1.7 * barb
    h = [z0 - 0.3 * mm, z0 + L, z0 + L + barb, z0 + L + barb + land, z0 + L + barb + land + tip]
    rad = [r, r, r + barb, r + barb, r - 0.6 * barb]
    halves = []
    for turn in (1.0, -1.0):
        rings = []
        for z, q in zip(h, rad):
            a0 = math.asin(0.5 * slot / q)
            a = np.linspace(a0, math.pi - a0, 20)
            rings.append(np.stack([turn * q * np.cos(a), turn * q * np.sin(a), np.full(20, z)], 1))
        halves.append(("+",) + loft(rings))
    root = ("+",) + lathe([(r + 0.05 * mm, za - 1.2 * mm), (r + 0.05 * mm, z0)], 40)
    m, rs = 0.4 * mm, r + cl
    hole = ("+",) + lathe([(rs + m, za - mm), (rs + m, z0), (rs, z0 + m), (rs, h[1]), (rs + barb, h[2]),
                           (rs + barb, h[4] + cl + 0.15 * mm)], 40)
    return [root] + halves, [hole], [("+",) + lathe([(r, za - 1.2 * mm), (r, za)], 40)], rs + max(m, barb)


def _snap(s, o, k, ls):
    r = _size(s, o, k, 1.8 * o["mm"])
    if r is None or ls < 0.7:
        return None
    plug, hole, root, foot = _post(r, s.zb, s.za, o, ls)
    return Joint("SNAP", 2 * r, foot, add_a=plug, cut_b=hole, deep_b=hole, root=root)


def _teeth(rt, r1, low, floor, h, n):
    a = np.arange(4 * n) * (2 * np.pi / (4 * n))
    c, s = np.cos(a), np.sin(a)
    wave = floor + h * np.array([0.0, 0.5, 1.0, 0.5])[np.arange(4 * n) % 4]

    def ring(r, z):
        return np.stack([r * c, r * s, np.broadcast_to(z, a.shape)], 1)

    return ("+",) + loft([ring(rt, low), ring(rt, wave), ring(r1, wave), ring(r1 - 0.5 * h, floor)],
                         (0, 0, low), (0, 0, floor))


def _click(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    rt = k * min(0.7 * s.R, 2.0 * o["peg_max_r"], s.R - cl - o["wall"])
    r = 0.42 * rt
    if r < 1.8 * mm or ls < 0.7:
        return None
    h = 0.6 * mm
    floor = s.zb + 0.4 * mm
    plug, hole, root, foot = _post(r, floor, s.za, o, ls)
    r1 = max(0.62 * rt, foot + cl + 0.3 * mm)
    if rt - r1 < 0.8 * mm:
        return None
    n = int(np.clip(round(2 * math.pi * 0.8 * rt / (1.7 * mm)), 8, 24))
    table = _teeth(rt, r1, s.za - 1.2 * mm, floor, h, n)
    room = _teeth(rt + cl, r1 - cl, s.za - mm, floor + cl, h, n)
    j = Joint("CLICK", 2 * rt, rt + cl, add_a=[table] + plug, cut_b=[room] + hole, deep_b=[room] + hole,
              root=[("+",) + lathe([(rt, s.za - 1.2 * mm), (rt, s.za)], 40)])
    j.teeth = n
    return j


def _clip(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    h = _size(s, o, k, 2.0 * mm)
    if h is None or ls < 0.7:
        return None
    th = min(max(0.45 * h, 1.2 * mm), 2.4 * mm)
    barb, L = _arm(th, mm, ls)
    if 2 * (h - th) < 2 * barb + 0.3 * mm:
        return None
    w = max(0.75 * h, 1.5 * mm)
    z0, low = s.zb, s.za - 1.2 * mm
    z1 = z0 + L
    top = z1 + barb + 0.3 * mm + 1.7 * barb
    arms = []
    for t in (1.0, -1.0):
        poly = [(h - th, z0 - 0.3 * mm), (h, z0 - 0.3 * mm), (h, z1), (h + barb, z1 + barb),
                (h + barb, z1 + barb + 0.3 * mm), (h - 0.6 * barb, top), (h - th, top)]
        arms.append(("+",) + prism([(t * y, z) for y, z in poly], -w, w, "x", (t * (h - 0.5 * th), z1 + barb)))
    root = ("+",) + box((-w, -h, low), (w, h, z0))
    m, hs, ws = 0.4 * mm, h + cl, w + cl
    end = top + cl + 0.15 * mm
    hole = [("+",) + prism([(-hs, s.za - mm), (hs, s.za - mm), (hs, z1), (hs + barb, z1 + barb), (hs + barb, end),
                            (-hs - barb, end), (-hs - barb, z1 + barb), (-hs, z1)], -ws, ws, "x",
                           (0.0, z1 + barb)),
            ("+",) + loft([[(-ws - m, -hs - m, z), (ws + m, -hs - m, z), (ws + m, hs + m, z), (-ws - m, hs + m, z)]
                           for z in (s.za - mm, z0)]
                          + [[(-ws, -hs, z0 + m), (ws, -hs, z0 + m), (ws, hs, z0 + m), (-ws, hs, z0 + m)]])]
    return Joint("CLIP", 2 * h, math.hypot(ws + m, hs + max(m, barb)), add_a=[root] + arms, cut_b=hole,
                 deep_b=hole, root=[("+",) + box((-w, -h, low), (w, h, s.za))])


def _pie(zc, up, b1, b2, R, x):
    a = np.linspace(-b1, math.pi + b2, 40)
    pts = [(R * math.cos(t), zc + up * R * math.sin(t)) for t in a] + [(0.0, zc)]
    return ("+",) + prism(pts, -x, x, "x", (0.0, zc + up * 0.3 * R))


def _hinge(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    if ls < 1:
        return None
    Rk = k * min(0.42 * s.R, 2.0 * o["peg_max_r"])
    room = s.R - cl - o["wall"]
    if room <= Rk:
        return None
    W = min(k * 0.8 * s.R, 3.0 * Rk, math.sqrt(room * room - Rk * Rk))
    rp = max(0.75 * mm, 0.32 * Rk)
    c = 0.36 * W
    if Rk - rp - cl < mm or 2 * c < 1.8 * mm or W - c - cl < 1.6 * mm:
        return None
    if s.zb - s.za - s.gap > 0.35 * Rk:
        return "not flat"
    side = 1.0 if s.exit("+x") <= s.exit("-x") else -1.0
    out = min(s.exit("+x"), s.exit("-x"))
    if out > 2.5 * s.reach[0] + 2 * mm:
        return "no way in for the pin"
    z, half = s.zm, 0.5 * s.gap
    bend = math.radians(0.5 * o["hinge_bend"])
    b1, b2 = {"BOTH": (bend, bend), "ONE": (bend, 0.0)}.get(o["hinge_way"], (0.0, bend))
    Rp, X = s.reach[2] + mm, s.reach[0] + mm
    end = W - 0.8 * mm
    chan = ("+",) + rod(rp + cl, *sorted((side * (W - 0.01 * mm), side * (max(out, W) + 2 * mm))), z=z)
    ck = Rk + cl
    seat_a = [("+",) + rod(ck, *sorted((t * c, t * (W + cl))), z=z, segs=48) for t in (1.0, -1.0)]
    seat_b = [("+",) + rod(ck, -c - cl, c + cl, z=z, segs=48)]
    knob_a = [("+",) + rod(Rk, -c, c, z=z, segs=48), ("-",) + rod(rp + cl, -W, W, z=z)]
    knob_b = [("+",) + rod(Rk, *sorted((t * (c + cl), t * W)), z=z, segs=48) for t in (1.0, -1.0)]
    knob_b.append(("-",) + rod(rp + 0.5 * cl, *sorted((-side * end, side * (W + mm))), z=z))
    pin = ("+",) + rod(rp, *sorted((-side * (end - 0.1 * mm), side * (W - 0.1 * mm))), z=z, cham=0.3 * mm)
    bore_a = ("+",) + rod(rp + cl, -W, W, z=z)
    bore_b = ("+",) + rod(rp + 0.5 * cl, *sorted((-side * end, side * W)), z=z)
    seat = [("+",) + rod(ck, -W - cl, W + cl, z=z, segs=48)]
    j = Joint("HINGE", 2 * Rk, math.hypot(W, Rk) + cl,
              add_a=knob_a, cut_a=[_pie(z - half, 1.0, b1, b2, Rp, X)] + seat_a + [bore_a, chan],
              add_b=knob_b, cut_b=[_pie(z + half, -1.0, b1, b2, Rp, X)] + seat_b + [bore_b, chan],
              loose=[([pin], (side, 0, 0))], deep_a=seat, deep_b=seat)
    j.bend = (b1 * 2, b2 * 2)
    return j


def _dovetail(s, o, k, ls):
    mm, cl = o["mm"], o["clearance"]
    if ls < 1:
        return None
    a = k * min(0.3 * s.R, o["peg_max_r"])
    if a < 1.2 * mm:
        return None
    if s.zb - s.za - s.gap > 0.6 * mm:
        return "not flat"
    way = min(("+y", "-y"), key=s.exit)
    out, t = s.exit(way), 1.0 if way[0] == "+" else -1.0
    if out > s.reach[1] + mm:
        return "cannot slide in"
    h = max(1.6 * mm, 0.9 * a)
    top, half, z = a + 0.35 * h, 0.5 * s.gap, s.zm
    za, zb, low = z - half, z + half, min(s.za, z - half) - 1.2 * mm
    back = 0.7 * k * s.R
    if out - 0.8 * mm < 0.3 * back:
        return None
    rail = ("+",) + prism([(-a, low), (a, low), (a, zb), (top, zb + h), (-top, zb + h), (-a, zb)],
                          *sorted((-t * back, t * (out - 0.8 * mm))), "y", (0.0, zb + 0.5 * h))
    A, B = a + cl, top + cl
    slot = [(-A, s.za - mm), (A, s.za - mm), (A, zb), (B, zb + h), (B, zb + h + cl), (-B, zb + h + cl), (-B, zb + h),
            (-A, zb)]
    hole = ("+",) + prism(slot, *sorted((-t * (back + cl), t * (out + 3 * mm))), "y", (0.0, zb + 0.5 * h))
    deep = ("+",) + prism(slot, *sorted((-t * (back + cl), t * max(out - o["wall"] - 1.5 * mm, 0.0))), "y",
                          (0.0, zb + 0.5 * h))
    j = Joint("DOVETAIL", 2 * a, math.hypot(B, back), add_a=[rail], cut_b=[hole], deep_b=[deep],
              root=[("+",) + box((-a, -0.5 * back, low), (a, 0.5 * back, za))])
    if s.zb - s.za - s.gap > 0.02 * mm:
        r = s.reach[2] + mm
        j.cut_a = [("+",) + lathe([(r, za), (r, s.zb + 0.2 * mm)], 64)]
        j.cut_b.insert(0, ("+",) + lathe([(r, s.za - 0.2 * mm), (r, zb)], 64))
    j.slide = way
    return j


BUILD = dict(PEG=_peg, STUD=_stud, DOWEL=_dowel, MAGNET=_magnet, BALL=_ball, SNAP=_snap,
             CLICK=_click, CLIP=_clip, HINGE=_hinge, DOVETAIL=_dovetail)


def smallest_face(kind, o):
    wide = Spot(1.0, 0, 0, 0)
    for R in np.arange(1.0, 40.0, 0.25) * o["mm"]:
        s = Spot(float(R), 0.0, 0.0, o["fit_gap"], exit_=lambda w, R=R: float(R))
        j = BUILD[kind](s, o, 1.0, 1.0)
        if isinstance(j, Joint) and j.foot + o["wall"] <= R:
            return 2.0 * float(R)
    return 2.0 * wide.R


FIXED = ("NONE", "PEG", "STUD", "DOWEL", "MAGNET", "CLIP")
TURN = ("BALL", "SNAP", "CLICK")
STEPS = ((1.0, 1.0), (1.0, 0.75), (0.8, 1.0), (0.8, 0.75), (0.65, 1.0), (0.65, 0.72), (0.5, 1.0), (0.4, 1.0))


def _nearest(P, X):
    if len(P) * len(X) > 3e6:
        from mathutils.kdtree import KDTree
        kd = KDTree(len(P))
        for i, p in enumerate(P.tolist()):
            kd.insert(p, i)
        kd.balance()
        return np.array([kd.find(x)[2] for x in X.tolist()])
    out = np.empty(len(X))
    for i in range(0, len(X), 400):
        D = X[i:i + 400, None] - P[None]
        out[i:i + 400] = np.sqrt((D * D).sum(2).min(1))
    return out


class Contact:

    def __init__(self, face, up, dn, P, N, area, free, tri):
        self.face, self.up, self.dn, self.P, self.N, self.area, self.free = face, up, dn, P, N, area, free
        self.tri = tri
        self.foot = None
        self.key = (face, up, dn)


def contacts(faces, solid_of, pieces):
    from mathutils.bvhtree import BVHTree
    of = {}
    for i, p in enumerate(pieces):
        of.setdefault(p["solid"], []).append(i)
    out = []
    for num, f in enumerate(faces):
        X, t, m = f["X"], f["tris"], len(f["nxt"])
        w = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
        ar = 0.5 * np.linalg.norm(w, axis=1)
        N = w / np.maximum(2 * ar, 1e-30)[:, None]
        P = X[t].mean(1)
        lab = {}
        for side, (X2, t2, tl) in f["share"].items():
            if (tl == tl[0]).all():
                lab[side] = np.full(len(t), solid_of[tl[0]])
                continue
            tree = BVHTree.FromPolygons(X2.tolist(), t2.tolist(), all_triangles=True)
            lab[side] = solid_of[tl[[tree.find_nearest(p)[2] for p in P.tolist()]]]
        a, b = lab[1], lab[-1]
        key = a * np.int64(1 << 31) + b
        for q in np.unique(key).tolist():
            s = key == q
            i, j = int(a[s][0]), int(b[s][0])
            if i == j or i not in of or j not in of:
                continue
            rim = np.concatenate([X[:m], P[~s]])
            free = _nearest(rim, P[s])
            pair = []
            for k in (i, j):
                if len(of[k]) == 1:
                    pair.append(of[k][0])
                    continue
                near = []
                for z in of[k]:
                    c = pieces[z]["verts"][pieces[z]["tris"][pieces[z]["cut"]]].mean(1)
                    c = c[::max(1, len(c) // 20000)]
                    near.append(float(np.median(_nearest(c, P[s][::max(1, int(s.sum()) // 200)])))
                                if len(c) else 1e30)
                pair.append(of[k][int(np.argmin(near))])
            out.append(Contact(num, pair[0], pair[1], P[s], N[s], float(ar[s].sum()), free,
                               np.flatnonzero(s)))
    return sorted(out, key=lambda c: -c.area)


class Placer:

    def __init__(self, depth, walls, volumes, o):
        self.depth, self.walls, self.vol, self.o = depth, walls, volumes, o
        self.taken = {}

    def _clear(self, piece, P, own=None):
        d = np.full(len(P), 1e30)
        for who, Q in self.taken.get(piece, ()):
            if who != own:
                m = ((P > Q.min(0) - 2 * self.o["mm"]) & (P < Q.max(0) + 2 * self.o["mm"])).all(1)
                if m.any():
                    d[m] = np.minimum(d[m], _nearest(Q, P[m]))
        return d

    def _deep(self, piece, con, P, high, wall):
        mm, face = self.o["mm"], con.face
        caps = [(w, s) for f, w, s in self.walls[piece] if f != face]
        reach = max(2.0 * mm, 1.5 * wall)
        d, _ = self.depth.solid(P, caps, reach)
        if (d > -wall).any():
            return False
        for f, w, s in self.walls[piece]:
            if f == face and con.foot is None and high.any():
                r, sg = np.full(int(high.sum()), reach), np.zeros(int(high.sum()))
                w.nearer(P[high], s, r, sg, np.zeros((len(r), 3)))
                if ((sg > 0) | ((sg < 0) & (r < 0.85 * wall))).any():
                    return False
        return float(self._clear(piece, P, con.key).min()) >= 0.8 * mm

    def inside(self, piece, face, P, wall):
        caps = [(w, s) for f, w, s in self.walls[piece] if f != face]
        return ((self.depth.solid(P, caps, max(2.0 * self.o["mm"], 1.5 * wall))[0] <= -wall)
                & (self._clear(piece, P) >= wall + 0.5 * self.o["mm"]))

    def book_foot(self, con, f):
        self.taken.setdefault(f.b, []).append((con.key, f.fill))

    def _axis(self, n, P):
        kind = self.o["hinge_axis"]
        if self.kind == "HINGE":
            pick = {"X": 0, "Y": 1, "Z": 2}.get(kind)
            if pick is None:
                pick = 0 if abs(n[0]) < 0.75 else 1
            x = np.eye(3)[pick]
            x = x - (x @ n) * n
            if np.linalg.norm(x) > 0.3:
                return x / np.linalg.norm(x)
        q = P - P.mean(0)
        q = q - (q @ n)[:, None] * n
        w, v = np.linalg.eigh(q.T @ q)
        x = v[:, 2] - (v[:, 2] @ n) * n
        return x / max(np.linalg.norm(x), 1e-9)

    def _exit(self, c, d, far):
        t = np.arange(0.0, far, 0.3 * self.o["mm"])
        out = np.flatnonzero(self.depth.model(c + t[:, None] * d)[0] > 0)
        return float(t[out[0]]) if len(out) else 1e9

    def fit(self, con, kind, flip=False):
        o, mm = self.o, self.o["mm"]
        self.kind = kind
        small = self.vol[con.up] <= self.vol[con.dn]
        first = small == (o["peg_on"] != "big")
        if con.foot is not None:
            first = con.up == con.foot.b
        if flip:
            first = not first
        why, best = "too small", None
        order = np.argsort(-con.free)
        spots = []
        for i in order.tolist():
            if con.free[i] < 0.3 * con.free[order[0]] or len(spots) == 5:
                break
            if all(np.linalg.norm(con.P[i] - con.P[j]) > 0.45 * con.free[order[0]] for j in spots):
                spots.append(i)
        for i in spots:
            c, R = con.P[i], float(con.free[i])
            near = np.linalg.norm(con.P - c, axis=1) < max(0.75 * R, 1.01 * float(
                np.partition(np.linalg.norm(con.P - c, axis=1), min(3, len(con.P) - 1))[min(3, len(con.P) - 1)]))
            nn = con.N[near].sum(0)
            if np.linalg.norm(nn) < 0.5 * near.sum():
                why = "not flat"
                continue
            nn = nn / np.linalg.norm(nn)
            for on_up in ((first,) if con.foot is not None else (first, not first)):
                a, b = (con.up, con.dn) if on_up else (con.dn, con.up)
                n = nn if on_up else -nn
                x = self._axis(n, con.P)
                M = np.stack([x, np.cross(n, x), n], 1)
                Q = (con.P - c) @ M
                z = Q[near, 2]
                lo, hi = float(z.min()), float(z.max())
                whole = kind in ("HINGE", "DOVETAIL")
                if whole:
                    lo, hi = float(Q[:, 2].min()), float(Q[:, 2].max())
                elif hi - lo > max(0.45 * R, 0.4 * mm):
                    why = "not flat"
                    continue
                g = 0.5 * o["fit_gap"]
                reach = (float(np.abs(Q[:, 0]).max()), float(np.abs(Q[:, 1]).max()),
                         float(np.hypot(Q[:, 0], Q[:, 1]).max()))
                far = 3.0 * reach[2] + 4 * mm
                zm = 0.5 * (lo + hi)
                memo = {}

                def leave(way, zm=zm, M=M):
                    if way not in memo:
                        d = M[:, "xyz".index(way[1])] * (1.0 if way[0] == "+" else -1.0)
                        memo[way] = self._exit(c + zm * M[:, 2], d, far)
                    return memo[way]

                spot = Spot(R, lo - g, hi + g, o["fit_gap"], reach, leave, zm)
                for k, ls in STEPS:
                    if best is not None and k <= best["k"]:
                        break
                    j = BUILD[kind](spot, o, k, ls)
                    if isinstance(j, str):
                        why = j
                        break
                    if j is None or j.foot > R:
                        continue
                    why = "too thin"
                    if self._fits(j, spot, M, c, a, b, con):
                        best = dict(joint=j, M=M, c=c, a=a, b=b, k=k, contact=con,
                                    stuck=kind in TURN and not _round_face(Q, 0.3 * mm))
                        break
                if best is not None:
                    break
            if best is not None and best["k"] == 1.0:
                break
        if best is None:
            return None, why
        self._book(best)
        return best, ""

    def _fits(self, j, s, M, c, a, b, con):
        o, step = self.o, 1.1 * self.o["mm"]
        for piece, solid, wall, up in ((b, j.deep_b, o["wall"], 1.0), (a, j.deep_a, o["wall"], -1.0),
                                       (a, j.root, 0.35 * o["wall"], -1.0)):
            if not solid:
                continue
            L = cloud(solid, step)
            L = L[(L[:, 2] >= s.za) if up > 0 else (L[:, 2] <= s.zb)]
            if not len(L):
                continue
            high = (L[:, 2] > s.zb + wall) if up > 0 else (L[:, 2] < s.za - wall)
            if not self._deep(piece, con, L @ M.T + c, high, wall):
                return False
        return True

    def _book(self, p):
        j = p["joint"]
        for piece, solid in ((p["a"], j.deep_a + j.root + j.cut_a[1:]), (p["b"], j.deep_b)):
            if solid:
                self.taken.setdefault(piece, []).append(
                    (p["contact"].key, cloud(solid, 1.1 * self.o["mm"]) @ p["M"].T + p["c"]))


def _round_face(Q, tol):
    d = np.hypot(Q[:, 0], Q[:, 1])
    i = np.minimum((d / max(float(d.max()), 1e-12) * 12).astype(int), 11)
    n = np.maximum(np.bincount(i, minlength=12), 1)
    rm, zm = np.bincount(i, weights=d, minlength=12) / n, np.bincount(i, weights=Q[:, 2], minlength=12) / n
    ok = np.bincount(i, minlength=12) > 0
    return float(np.percentile(np.abs(Q[:, 2] - np.interp(d, rm[ok], zm[ok])), 90)) <= tol


def _on_foot(c, f, gap):
    sgn = 1.0 if c.up == f.a else -1.0
    P = np.c_[f.end[:, :2], np.full(len(f.end), f.z + 0.5 * gap)] @ f.M.T + f.c
    out = Contact(c.face, c.up, c.dn, P, np.tile(f.M[:, 2] * sgn, (len(P), 1)), f.area, f.end[:, 2], c.tri)
    out.foot = f
    return out


def plan(cons, placer, o, want=None, bowls=(), feet=None):
    want = want or {}
    top = max([max(c.up, c.dn) for c in cons], default=0) + 1
    root = list(range(top))
    placed, based, seams, done, stood = [], [], [], set(), set()

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    def pair(c):
        return (min(c.up, c.dn), max(c.up, c.dn))

    for c in sorted(cons, key=lambda c: (pair(c) not in want, -c.area)):
        q = pair(c)
        w = want.get(q, {})
        kind, flip = w.get("kind", o["connector"]), w.get("flip", False)
        flat = feet is not None and w.get("feet", o["feet"]) and kind in FIXED
        s = dict(a=q[0], b=q[1], connector="NONE", skipped="", area=c.area, asked=kind, bowl=c.face in bowls,
                 contact=c, flip=flip, feet=bool(w.get("feet", o["feet"])))
        seams.append(s)
        if kind == "NONE" and not flat:
            continue
        if q in done:
            s["skipped"] = "second face of the same two parts"
            continue
        if q not in want and find(c.up) == find(c.dn):
            s["skipped"] = "not needed"
            continue
        if s["bowl"]:
            s["skipped"] = "an inlay, its pocket locates it"
            root[find(c.up)] = find(c.dn)
            continue
        f = None
        if flat:
            small = c.up if placer.vol[c.up] <= placer.vol[c.dn] else c.dn
            if small not in stood:
                f, s["no_foot"] = feet(c)
            if f is not None:
                stood.add(small)
                placer.book_foot(c, f)
                based.append((f, c))
                s["foot"] = dict(area=f.area, share=f.share, deep=f.step, piece=small)
                done.add(q)
                root[find(c.up)] = find(c.dn)
                if kind == "NONE" or (kind in ("PEG", "STUD") and f.hold >= 1.5 * o["mm"]):
                    s["connector"], s["size"] = "FOOT", 0.0
                    continue
        if kind == "NONE":
            continue
        at = c if f is None else _on_foot(c, f, o["fit_gap"])
        got, why = placer.fit(at, kind, flip)
        if got is None and kind not in ("PEG", "STUD", "DOWEL") and o["fallback"] and (
                f is None or f.hold < 1.5 * o["mm"]):
            got, _ = placer.fit(at, "PEG", flip)
            if got is not None:
                s["instead"] = why
        if got is None:
            if f is not None:
                s["connector"], s["size"] = "FOOT", 0.0
                if kind not in ("PEG", "STUD"):
                    s["instead"] = why
            else:
                s["skipped"] = why
            continue
        s["connector"], s["size"], s["centre"] = got["joint"].kind, got["joint"].size, got["c"]
        s["stuck"], s["plug"] = got["stuck"], got["a"]
        got["seam"] = s
        placed.append(got)
        done.add(q)
        root[find(c.up)] = find(c.dn)
    return placed, based, seams


_SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
             "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def digits(text, x, y, z0, z1, h, stroke):
    w = 0.55 * h
    step = w + 2.0 * stroke
    out = []
    x0 = x - 0.5 * (len(text) * step - 2.0 * stroke)
    e, half = 0.5 * stroke, 0.5 * h
    for ch in text:
        at = dict(a=(0, w, h, h), g=(0, w, half, half), d=(0, w, 0, 0), f=(0, 0, half, h), b=(w, w, half, h),
                  e=(0, 0, 0, half), c=(w, w, 0, half))
        for q in _SEGMENTS[ch]:
            a, b, c, d = at[q]
            out.append(("-",) + box((x0 + a - e, y - half + c - e, z0), (x0 + b + e, y - half + d + e, z1)))
        x0 += step
    return out


def test_strip(kind, o, size, gaps):
    o = dict(o, fallback=False)
    mm, wall = o["mm"], max(o["wall"], 1.6 * o["mm"])
    if kind == "HINGE":
        R = max(1.1 * size, 5.6 * mm)
        o["peg_max_r"] = max(o["peg_max_r"], R)
    else:
        R = 10.0 * size
        o.update(peg_fill=1.0, peg_max_r=0.5 * size)
        if kind == "CLICK":
            o["peg_max_r"] = max(0.5 * size, 2.3 * mm)
        elif kind in ("SNAP", "CLIP"):
            o["peg_max_r"] = max(0.5 * size, (1.8 if kind == "SNAP" else 2.0) * mm)
        elif kind == "BALL":
            o["peg_max_r"] = max(0.5 * size, o["ball_min_r"])
        elif kind == "DOVETAIL":
            R = 5.0 / 3.0 * max(size, 2.4 * mm)
    if kind == "HINGE" or kind == "DOVETAIL":
        half = R + (0.4 * mm if kind == "HINGE" else 0.0)
    else:
        probe = BUILD[kind](Spot(R, 0.0, 0.0, 0.0), dict(o, clearance=max(gaps)), 1.0, 1.0)
        half = probe.foot + wall
    g = o["fit_gap"] if kind in ("HINGE", "DOVETAIL") else 0.0

    def make(cl):
        s = Spot(R, -0.5 * g, 0.5 * g, g, (half, half, math.hypot(half, half)), lambda way: half)
        return BUILD[kind](s, dict(o, clearance=cl), 1.0, 1.0)

    all_j = [make(cl) for cl in gaps]
    if any(not isinstance(j, Joint) for j in all_j):
        return []
    text_h, stroke = 4.5 * mm, 0.9 * mm
    lane = text_h + 2.4 * mm
    pitch = max(2 * half, 2 * (0.55 * text_h + stroke) + 2.5 * mm)
    turn = np.diag([1.0, -1.0, -1.0])
    top = max(float(max(V[:, 2].max() for _, V, _ in (j.deep_b or j.cut_b))) for j in all_j) + wall
    names = ["%02d" % int(round(cl / mm * 100)) for cl in gaps]
    out = []
    deep = max(4.0 * mm, 0.5 * g + 1.2 * mm + wall)
    if kind == "HINGE":
        Rk = 0.5 * all_j[0].size
        deep = top = Rk + max(gaps) + wall
        for i, (j, cl, nm) in enumerate(zip(all_j, gaps, names)):
            c = np.array([i * (2 * half + 3 * mm), 0.0, 0.0])
            for tag, add, cut, M, y in (("A", j.add_a, j.cut_a, np.eye(3), 0.0),
                                        ("B", j.add_b, j.cut_b, turn, 2 * half + 3 * mm)):
                body = ("+",) + (box((-half, -half, -deep), (half, half, -0.5 * g)) if tag == "A"
                                 else box((-half, -half, 0.5 * g), (half, half, top)))
                solid = [body] + [("-",) + s[1:] for s in cut]
                solid += [q for q in add]
                solid = moved(solid, M, c + [0, y, deep])
                num = digits(nm, 0.0, 0.0, -0.6 * mm, mm, 0.8 * text_h, stroke)
                front = np.array([c[0], c[1] + y - half, 0.55 * deep])
                S = np.stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]], 1)
                solid += [("-", V, T) for _, V, T in moved(num, S, front)]
                out.append(("hinge_%s_%s" % (nm, tag), solid))
            pin, ax = j.loose[0]
            stood = np.stack([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]], 1)
            P = moved(pin, stood, np.zeros(3))
            P = [(s, V + [c[0], -half - 5 * mm - 0.5 * all_j[0].size, -V[:, 2].min()], T) for s, V, T in P]
            out.append(("hinge_%s_pin" % nm, P))
        return out
    n = len(gaps)
    y1 = half + lane
    bar = [("+",) + box((-0.5 * pitch, -half, 0.0), ((n - 0.5) * pitch, y1, top - 0.5 * g))]
    for i, (j, nm) in enumerate(zip(all_j, names)):
        c = np.array([i * pitch, 0.0, top])
        M = turn
        if kind == "DOVETAIL" and j.slide == "-y":
            M = np.diag([-1.0, 1.0, -1.0])
        bar += [("-", V, T) for _, V, T in moved(j.cut_b, M, c)]
        bar += digits(nm, i * pitch, half + 0.5 * lane - 0.4 * mm, top - 0.5 * g - 0.6 * mm, top + mm, text_h, stroke)
    out.append(("sockets", bar))
    j = all_j[0]
    if j.add_a:
        grip = [("+",) + box((-half, -half, -deep), (half, half, -0.5 * g))] + j.add_a
        out.append(("plug", moved(grip, np.eye(3), np.array([0.0, -2 * half - 4 * mm, deep]))))
    for solid, ax in j.loose:
        low = min(float(V[:, 2].min()) for _, V, _ in solid)
        out.append(("pin", moved(solid, np.eye(3), np.array([0.0, -half - 4 * mm - 0.5 * j.size, -low]))))
    return out
