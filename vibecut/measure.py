import math
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


WELD_MM = 1e-4
PLANE_ANGLE = 2.0
PLANE_DIST = 0.03
CIRCLE_TOL = 0.02
CIRCLE_ABS = 0.05
BAND_ANGLE = 32.0
RECT_FILL = 0.85
MIN_DEPTH = 0.15
SAME_TOL = 0.05
MAX_FACES = 3000000
SEARCH_SECONDS = 8.0
MANY_REGIONS = 5000
MAX_LOOP_SAMPLES = 72


class MeshData:
    __slots__ = ("V", "T", "N", "A", "C", "nb", "bvh", "diag", "offset",
                 "_regions")

    def __init__(self, verts, tris, weld=True):
        V = np.asarray(verts, np.float64).reshape(-1, 3)
        T = np.asarray(tris, np.int64).reshape(-1, 3)
        self.offset = V.mean(axis=0) if len(V) else np.zeros(3)
        V = V - self.offset
        if len(V) and weld:
            q = np.round(V / WELD_MM).astype(np.int64)
            _, first, inv = np.unique(q, axis=0, return_index=True,
                                      return_inverse=True)
            V = V[first]
            T = inv.ravel()[T]
        e1 = V[T[:, 1]] - V[T[:, 0]]
        e2 = V[T[:, 2]] - V[T[:, 0]]
        cr = np.cross(e1, e2)
        dbl = np.linalg.norm(cr, axis=1)
        ok = dbl > 1e-12
        T, cr, dbl = T[ok], cr[ok], dbl[ok]
        self.V, self.T = V, T
        self.N = cr / dbl[:, None]
        self.A = dbl * 0.5
        self.C = V[T].mean(axis=1) if len(T) else np.zeros((0, 3))
        self.diag = float(np.linalg.norm(np.ptp(V, axis=0))) if len(V) else 0.0
        self.nb = _neighbours(T, len(V)) if weld else None
        self.bvh = (BVHTree.FromPolygons(V.tolist(), T.tolist(),
                                         all_triangles=True)
                    if len(T) else None)
        self._regions = None

    def ray(self, origin, direction, max_dist=None):
        if self.bvh is None:
            return None
        o = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
        d = Vector((float(direction[0]), float(direction[1]),
                    float(direction[2])))
        hit = (self.bvh.ray_cast(o, d) if max_dist is None
               else self.bvh.ray_cast(o, d, max_dist))
        return None if hit[0] is None else float(hit[3])

    def ray_full(self, origin, direction):
        if self.bvh is None:
            return None
        hit = self.bvh.ray_cast(Vector([float(c) for c in origin]),
                                Vector([float(c) for c in direction]))
        return None if hit[0] is None else hit


def _neighbours(T, n_verts):
    m = len(T)
    nb = np.full(m * 3, -1, np.int64)
    if not m:
        return nb.reshape(0, 3)
    e = np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
    e = np.sort(e.reshape(-1, 2), axis=1)
    key = e[:, 0] * (n_verts + 1) + e[:, 1]
    order = np.argsort(key, kind='stable')
    ks = key[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    count = np.diff(np.r_[start, len(ks)])
    two = start[count == 2]
    h1, h2 = order[two], order[two + 1]
    nb[h1] = h2 // 3
    nb[h2] = h1 // 3
    return nb.reshape(m, 3)


def mm_per_unit(scene):
    us = scene.unit_settings
    if us.system == 'NONE' or abs(us.scale_length - 1.0) < 1e-9:
        return 1.0
    return round(us.scale_length * 1000.0, 6)


def mesh_data_from_object(ob, scale=1.0, selected_only=False, weld=True):
    if ob.mode == 'EDIT':
        ob.update_from_editmode()
    me = ob.data
    me.calc_loop_triangles()
    nv, nt, npoly = len(me.vertices), len(me.loop_triangles), len(me.polygons)
    if not nv or not nt:
        return None
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tp = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get("polygon_index", tp)
    keep = np.empty(npoly, bool)
    me.polygons.foreach_get("hide", keep)
    keep = ~keep
    if selected_only:
        sel = np.empty(npoly, bool)
        me.polygons.foreach_get("select", sel)
        keep &= sel
    tri = tri.reshape(nt, 3)[keep[tp]]
    if not len(tri):
        return None
    mw = np.array(ob.matrix_world, np.float64)
    V = co.reshape(nv, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    return MeshData(V * scale, tri, weld)


def mesh_signature(ob):
    if ob.mode == 'EDIT':
        ob.update_from_editmode()
    me = ob.data
    nv, npoly = len(me.vertices), len(me.polygons)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    hide = np.empty(npoly, bool)
    me.polygons.foreach_get("hide", hide)
    w = np.arange(1, 8, dtype=np.float64)
    mix = float((co[:len(co) // 7 * 7].reshape(-1, 7).astype(np.float64)
                 @ w).sum())
    return (nv, npoly, int(hide.sum()), float(co.sum(dtype=np.float64)), mix,
            tuple(round(c, 6) for row in ob.matrix_world for c in row))


class Region:
    __slots__ = ("id", "tris", "n", "d", "area", "centroid", "loops")


def flat_regions(md):
    if md._regions is not None:
        return md._regions
    m = len(md.T)
    cos_t = math.cos(math.radians(PLANE_ANGLE))
    nb = md.nb
    safe = np.where(nb >= 0, nb, 0)
    dots = np.einsum('ij,ikj->ik', md.N, md.N[safe])
    walk = (nb >= 0) & (dots >= cos_t)
    alone = ~walk.any(axis=1)
    order = np.argsort(-md.A)
    order = order[~alone[order]].tolist()
    lab = np.where(alone, -2, -1).tolist()
    walk = walk.tolist()
    nbl, Nl = nb.tolist(), md.N.tolist()
    Vl, Tl, Cl = md.V.tolist(), md.T.tolist(), md.C.tolist()
    groups = []
    for s in order:
        if lab[s] != -1:
            continue
        n0, c0 = Nl[s], Cl[s]
        d0 = n0[0] * c0[0] + n0[1] * c0[1] + n0[2] * c0[2]
        rid = len(groups)
        lab[s] = rid
        mem, stack = [s], [s]
        while stack:
            t = stack.pop()
            row, wk = nbl[t], walk[t]
            for k in (0, 1, 2):
                if not wk[k]:
                    continue
                u = row[k]
                if lab[u] != -1:
                    continue
                nu = Nl[u]
                if nu[0] * n0[0] + nu[1] * n0[1] + nu[2] * n0[2] < cos_t:
                    continue
                for vi in Tl[u]:
                    p = Vl[vi]
                    if abs(p[0] * n0[0] + p[1] * n0[1] + p[2] * n0[2]
                           - d0) > PLANE_DIST:
                        break
                else:
                    lab[u] = rid
                    mem.append(u)
                    stack.append(u)
        if len(mem) == 1:
            lab[s] = -2
            continue
        groups.append(mem)
    label = np.full(m, -1, np.int64)
    regions = []
    for mem in groups:
        r = Region()
        r.id = len(regions)
        r.tris = np.asarray(mem, np.int64)
        label[r.tris] = r.id
        a = md.A[r.tris]
        n = (md.N[r.tris] * a[:, None]).sum(axis=0)
        r.n = n / np.linalg.norm(n)
        r.area = float(a.sum())
        r.centroid = (md.C[r.tris] * a[:, None]).sum(axis=0) / r.area
        r.d = float(r.n @ r.centroid)
        r.loops = None
        regions.append(r)
    md._regions = (label, regions)
    return md._regions


def region_loops(md, label, r):
    if r.loops is not None:
        return r.loops
    T, nb = md.T, md.nb
    out = {}
    for t in r.tris.tolist():
        for k in (0, 1, 2):
            u = int(nb[t, k])
            if u >= 0 and label[u] == r.id:
                continue
            a, b = int(T[t, k]), int(T[t, (k + 1) % 3])
            out.setdefault(a, []).append((b, u))
    loops = []
    while out:
        a0 = next(iter(out))
        ids, across = [], []
        a = a0
        for _ in range(100000):
            nxt = out.get(a)
            if not nxt:
                break
            b, u = nxt.pop()
            if not nxt:
                del out[a]
            ids.append(a)
            across.append(u)
            a = b
            if a == a0:
                break
        if len(ids) >= 3 and a == a0:
            loops.append((np.asarray(ids, np.int64),
                          np.asarray(across, np.int64)))
    r.loops = loops
    return loops


def plane_axes(n):
    n = np.asarray(n, float)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def poly_area_centroid(P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() * 0.5
    if abs(a) < 1e-12:
        return 0.0, P.mean(axis=0)
    return float(a), np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * a)


def point_in_poly(p, P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cond = (y > p[1]) != (y1 > p[1])
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = x + (p[1] - y) * (x1 - x) / (y1 - y)
    return bool(np.count_nonzero(cond & (p[0] < xi)) % 2)


def _corners(P, min_turn_deg=8.0):
    d1 = P - np.roll(P, 1, axis=0)
    d2 = np.roll(P, -1, axis=0) - P
    l1 = np.linalg.norm(d1, axis=1)
    l2 = np.linalg.norm(d2, axis=1)
    ok = (l1 > 1e-9) & (l2 > 1e-9)
    cosang = np.ones(len(P))
    cosang[ok] = (d1[ok] * d2[ok]).sum(axis=1) / (l1[ok] * l2[ok])
    return np.flatnonzero(cosang < math.cos(math.radians(min_turn_deg)))


def fit_circle(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(axis=1)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return P.mean(axis=0), 0.0, float("inf")
    c = sol[:2]
    r2 = sol[2] + c @ c
    if r2 <= 0:
        return c, 0.0, float("inf")
    r = math.sqrt(r2)
    return c, r, float(np.abs(np.linalg.norm(P - c, axis=1) - r).max())


def _hull(P):
    pts = sorted(set(map(tuple, np.round(P, 9).tolist())))
    if len(pts) < 3:
        return np.asarray(pts, float)

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.asarray(half(pts) + half(reversed(pts)), float)


def min_rect(P):
    H = _hull(P)
    if len(H) < 3:
        ext = np.ptp(P, axis=0)
        return float(ext[0]), float(ext[1]), P.mean(axis=0), np.array([1.0, 0])
    d = np.roll(H, -1, axis=0) - H
    ln = np.linalg.norm(d, axis=1)
    d = d[ln > 1e-12] / ln[ln > 1e-12][:, None]
    perp = np.c_[-d[:, 1], d[:, 0]]
    pu, pv = H @ d.T, H @ perp.T
    w, h = np.ptp(pu, axis=0), np.ptp(pv, axis=0)
    i = int(np.argmin(w * h))
    cu = (pu[:, i].max() + pu[:, i].min()) * 0.5
    cv = (pv[:, i].max() + pv[:, i].min()) * 0.5
    c = cu * d[i] + cv * perp[i]
    if w[i] >= h[i]:
        return float(w[i]), float(h[i]), c, d[i]
    return float(h[i]), float(w[i]), c, perp[i]


def classify_shape(P):
    area, cen = poly_area_centroid(P)
    area = abs(area)
    w, h, rc, ax = min_rect(P)
    out = {"kind": "shape", "w": w, "h": h, "centre": rc, "axis": ax,
           "area": area, "sides": 0}
    if len(P) >= 8:
        c, r, err = fit_circle(P)
        if r > 0 and err <= max(CIRCLE_TOL * r, CIRCLE_ABS):
            ang = np.sort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
            if np.diff(np.r_[ang, ang[0] + 2 * math.pi]).max() <= math.radians(72):
                out.update(kind="round", w=2 * r, h=2 * r, centre=c)
                return out
    cor = _corners(P)
    k = len(cor)
    if 3 <= k <= 7 and k != 4:
        c, r, err = fit_circle(P[cor])
        if r > 0 and err <= max(CIRCLE_TOL * r, CIRCLE_ABS):
            ang = np.sort(np.arctan2(P[cor, 1] - c[1], P[cor, 0] - c[0]))
            gap = np.diff(np.r_[ang, ang[0] + 2 * math.pi])
            if gap.max() <= 1.6 * (2 * math.pi / k):
                flats = 2 * r * math.cos(math.pi / k)
                out.update(kind="poly", sides=k, centre=c,
                           w=2 * r, h=flats if k % 2 == 0 else 2 * r)
                return out
    if w * h > 1e-12 and area / (w * h) >= RECT_FILL:
        out["kind"] = "rect"
    return out


def outside_size(md, regions=None):
    V = md.V
    lo, hi = V.min(axis=0), V.max(axis=0)
    out = {"aabb": tuple((hi - lo).tolist()), "aabb_min": lo, "aabb_max": hi,
           "true": None, "frame": None}
    if not regions:
        return out
    total = float(md.A.sum())
    flat = sum(r.area for r in regions)
    if total <= 0 or flat < 0.3 * total:
        return out
    cos_same = math.cos(math.radians(2.0))
    dirs = []
    for r in sorted(regions, key=lambda r: -r.area)[:400]:
        for d in dirs:
            dot = float(d[0] @ r.n)
            if abs(dot) >= cos_same:
                d[1] += r.area
                break
        else:
            dirs.append([r.n.copy(), r.area])
    dirs = [d for d in dirs if d[1] >= 0.02 * total]
    dirs.sort(key=lambda d: -d[1])
    best = None
    for i, (a1, _) in enumerate(dirs[:6]):
        for a2, _ in dirs:
            if abs(float(a1 @ a2)) > 0.035:
                continue
            a2 = a2 - (a2 @ a1) * a1
            a2 /= np.linalg.norm(a2)
            F = np.array([a1, a2, np.cross(a1, a2)])
            p = V @ F.T
            ext = np.ptp(p, axis=0)
            vol = float(ext.prod())
            if best is None or vol < best[0] * 0.999:
                best = (vol, F, p.min(axis=0), p.max(axis=0))
            break
    if best is None:
        return out
    ext = best[3] - best[2]
    if np.allclose(np.sort(ext), np.sort(hi - lo), rtol=0.005, atol=0.02):
        return out
    out.update(true=tuple(sorted(ext.tolist(), reverse=True)), frame=best[1],
               frame_min=best[2], frame_max=best[3])
    return out


def _loop_samples(P3, n):
    a, b = P3, np.roll(P3, -1, axis=0)
    e = b - a
    ln = np.linalg.norm(e, axis=1)
    keep = ln > 1e-6
    a, e, ln = a[keep], e[keep], ln[keep]
    left = np.cross(n, e / ln[:, None])
    fr = (0.15, 0.5, 0.85) if len(a) * 3 <= MAX_LOOP_SAMPLES else (0.5,)
    step = max(1, int(math.ceil(len(a) * len(fr) / MAX_LOOP_SAMPLES)))
    pts, dirs = [], []
    for i in range(0, len(a), step):
        for f in fr:
            pts.append(a[i] + e[i] * f)
            dirs.append(left[i])
    return np.asarray(pts), np.asarray(dirs)


def _median(vals):
    return float(np.median(vals)) if len(vals) else None


def _feature(kind, shape, w, h, centre, n, axis, outline, **more):
    f = {"kind": kind, "shape": shape, "w": float(w), "h": float(h),
         "sides": 0, "centre": np.asarray(centre, float),
         "n": np.asarray(n, float), "axis": np.asarray(axis, float),
         "outline": outline, "depth": None, "walls": None, "thin": None,
         "through": False, "behind": None, "mouth": None, "note": "",
         "source": "mouth", "up": False, "body": False,
         "both_ends": False}
    f.update(more)
    return f


def _loop_feature(md, label, r, ids, across, outer):
    n = r.n
    P3 = md.V[ids]
    nxt = np.roll(P3, -1, axis=0)
    ln = np.linalg.norm(nxt - P3, axis=1)
    total = float(ln.sum())
    has = across >= 0
    if total <= 0 or ln[has].sum() < 0.9 * total:
        return None
    beyond = np.where(has, across, 0)
    side = (md.C[beyond] - (P3 + nxt) * 0.5) @ n
    turned = has & (np.abs(md.N[beyond] @ n) <= 0.95)
    rise = float(ln[turned & (side > 1e-5)].sum())
    drop = float(ln[turned & (side < -1e-5)].sum())
    if rise + drop < 0.5 * total:
        return None
    rise, drop = rise / (rise + drop), drop / (rise + drop)
    if outer and rise < 0.9:
        return None
    if not outer and rise < 0.9 and drop < 0.9:
        return None
    u, v = plane_axes(n)
    o = r.centroid
    P = np.c_[(P3 - o) @ u, (P3 - o) @ v]
    area, _ = poly_area_centroid(P)
    if abs(area) < 1e-6 or (not outer and area > 0):
        return None
    sh = classify_shape(P)
    size = min(sh["w"], sh["h"])
    if size <= 0:
        return None
    eps = max(1e-3, 1e-5 * md.diag)
    delta = min(max(0.01 * size, 0.01), 0.03)
    pts, left = _loop_samples(P3, n)
    f = _feature("hole", sh["kind"], sh["w"], sh["h"],
                 o + sh["centre"][0] * u + sh["centre"][1] * v, n,
                 sh["axis"][0] * u + sh["axis"][1] * v, P3,
                 sides=sh["sides"])

    if outer or rise >= 0.9:
        up = [md.ray(p - l * delta + n * eps * 0.01, n)
              for p, l in zip(pts, left)]
        good = [d for d in up if d is not None and d >= MIN_DEPTH]
        if len(good) < 0.8 * len(up):
            return None
        f.update(kind="pocket" if outer else "raised", depth=_median(good),
                 up=True, source="floor" if outer else "mouth")
        return f

    wall = [md.ray(p + l * delta - n * eps, -n) for p, l in zip(pts, left)]
    wall = [d for d in wall if d is not None]
    if wall:
        f["walls"] = _median(wall)
        if min(wall) < 0.8 * f["walls"]:
            f["thin"] = float(min(wall))
    c2 = sh["centre"]
    ring = [c2 + 0.9 * (p - c2) for p in P[::max(1, len(P) // 16)]]
    ring = [q for q in ring if point_in_poly(q, P)]
    flat = []
    for q in ring:
        hit = md.ray_full(o + q[0] * u + q[1] * v + n * eps, -n)
        if hit is not None and abs(float(md.N[hit[2]] @ n)) >= 0.9:
            flat.append(float(hit[3]))
    centre_in = point_in_poly(c2, P)
    hit_c = md.ray(f["centre"] + n * eps, -n) if centre_in else None
    w = f["walls"]
    if ring and len(flat) >= 0.6 * len(ring):
        d = _median(flat)
        if w is None or d <= w + max(0.05, 0.05 * d):
            f.update(kind="pocket", depth=d)
            if centre_in and (hit_c is None
                              or hit_c > d + max(0.05, 0.05 * d)):
                f["note"] = "opens further in the middle"
        else:
            f["behind"] = d
    elif hit_c is not None:
        if w is None or hit_c <= w + max(0.05, 0.05 * hit_c):
            f.update(kind="pocket", depth=hit_c)
        else:
            f["behind"] = hit_c
    elif ring and centre_in and not flat:
        f["through"] = True
    return f


def _narrowest(md, f):
    D = f["depth"] if f["depth"] is not None else f["walls"]
    if (D is None or f["kind"] == "raised"
            or f["shape"] not in ("round", "rect")):
        return
    n, ax = f["n"], f["axis"]
    ay = np.cross(n, ax)
    sign = 1.0 if f["up"] else -1.0
    eps = max(1e-3, 1e-5 * md.diag)
    clear = md.ray(f["centre"] - n * (sign * eps), n * sign)
    if clear is not None and clear < 0.8 * D:
        return
    ws, hs = [], []
    for fr in (0.25, 0.5, 0.75):
        q = f["centre"] + n * (sign * D * fr)
        if f["shape"] == "round":
            ds = []
            for k in range(8):
                a = math.pi * k / 8.0
                d = math.cos(a) * ax + math.sin(a) * ay
                d1, d2 = md.ray(q, d), md.ray(q, -d)
                if d1 is None or d2 is None:
                    return
                ds.append(d1 + d2)
            ws.append(float(np.median(ds)))
            continue
        for off in (-0.3, 0.0, 0.3):
            for vals, d, o in ((ws, ax, ay * (off * f["h"])),
                               (hs, ay, ax * (off * f["w"]))):
                d1, d2 = md.ray(q + o, d), md.ray(q + o, -d)
                if d1 is None or d2 is None:
                    return
                vals.append(d1 + d2)
    if f["shape"] == "round":
        w = h = min(ws)
    else:
        w, h = min(ws), min(hs)
    tol = max(0.1, 0.01 * f["w"])
    if ((w < f["w"] - tol or h < f["h"] - tol)
            and w > 0.4 * f["w"] and h > 0.4 * f["h"]):
        f["mouth"] = (f["w"], f["h"])
        f["w"], f["h"] = min(w, f["w"]), min(h, f["h"])


def _wall_bands(md):
    m = len(md.T)
    nb, N = md.nb, md.N
    safe = np.where(nb >= 0, nb, 0)
    Nn = N[safe]
    walk = (nb >= 0) & (np.einsum('ij,ikj->ik', N, Nn)
                        >= math.cos(math.radians(BAND_ANGLE)))
    cr = np.cross(N[:, None, :], Nn)
    crl = np.linalg.norm(cr, axis=2)
    ok = walk.any(axis=1)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        triple = np.abs(np.einsum('ij,ij->i', cr[:, i], Nn[:, j]))
        ok &= ~(walk[:, i] & walk[:, j]
                & (triple > 0.2 * crl[:, i] * crl[:, j] + 1e-6))
    cand = np.flatnonzero(ok)
    k = len(cand)
    if k < 12:
        return []
    remap = np.full(m, -1, np.int64)
    remap[cand] = np.arange(k)
    nbl = np.where(walk[cand] & ok[safe[cand]], remap[safe[cand]],
                   -1).tolist()
    seen = [False] * k
    bands = []
    for s in range(k):
        if seen[s]:
            continue
        seen[s] = True
        mem, stack = [s], [s]
        while stack:
            for u in nbl[stack.pop()]:
                if u >= 0 and not seen[u]:
                    seen[u] = True
                    mem.append(u)
                    stack.append(u)
        if len(mem) >= 12:
            bands.append(cand[mem])
    return bands


def find_round_walls(md):
    out = []
    for idx in _wall_bands(md):
        N, A = md.N[idx], md.A[idx]
        w, vec = np.linalg.eigh((N * A[:, None]).T @ N / A.sum())
        if w[0] > 0.004 or w[1] < 0.12:
            continue
        axis = vec[:, 0]
        if np.abs(N @ axis).max() > 0.2:
            continue
        u, v = plane_axes(axis)
        vid = np.unique(md.T[idx])
        Q = md.V[vid]
        c2, r, err = fit_circle(np.c_[Q @ u, Q @ v])
        if r <= 0 or err > max(CIRCLE_TOL * r, CIRCLE_ABS):
            continue
        C = md.C[idx]
        rad = np.c_[C @ u, C @ v] - c2
        ang = np.sort(np.arctan2(rad[:, 1], rad[:, 0]))
        if np.diff(np.r_[ang, ang[0] + 2 * math.pi]).max() > math.radians(100):
            continue
        rad /= np.linalg.norm(rad, axis=1)[:, None]
        outward = float((A * ((N @ u) * rad[:, 0] + (N @ v) * rad[:, 1])).sum())
        along = Q @ axis
        lo, hi = float(along.min()), float(along.max())
        if hi - lo < MIN_DEPTH:
            continue
        base = c2[0] * u + c2[1] * v
        ring = [base + r * (math.cos(a) * u + math.sin(a) * v)
                for a in np.linspace(0, 2 * math.pi, 33)[:-1]]
        length = hi - lo
        if outward > 0:
            f = _feature("raised", "round", 2 * r, 2 * r, base + axis * lo,
                         axis, u, np.asarray(ring) + axis * lo,
                         depth=length, up=True, source="wall")
            far = md.V - base
            far = far - np.outer(far @ axis, axis)
            f["body"] = bool(np.linalg.norm(far, axis=1).max() <= 1.02 * r)
        else:
            mid = base + axis * (lo + hi) * 0.5
            reach = length * 0.5 + 0.6 * r + 0.1
            d_hi, d_lo = md.ray(mid, axis), md.ray(mid, -axis)
            open_hi = d_hi is None or d_hi > reach
            open_lo = d_lo is None or d_lo > reach
            if open_lo and not open_hi:
                axis, lo, hi = -axis, -hi, -lo
                open_hi, open_lo = True, False
            f = _feature("hole", "round", 2 * r, 2 * r, base + axis * hi,
                         axis, u, np.asarray(ring) + axis * hi,
                         walls=length, source="wall")
            if open_hi and open_lo:
                f["through"] = True
            elif open_hi:
                f.update(kind="pocket", depth=length)
        out.append(f)
    return out


def find_gaps(md, label, regions, feats):
    eps = max(1e-3, 1e-5 * md.diag)
    cos_par = math.cos(math.radians(3.0))
    seen, out = set(), []
    for r in sorted(regions, key=lambda r: -r.area)[:400]:
        if r.area < 1.0:
            break
        t = int(r.tris[np.argmax(md.A[r.tris])])
        p = md.C[t]
        hit = md.ray_full(p + r.n * eps, r.n)
        if hit is None:
            continue
        other = int(label[hit[2]])
        if other < 0 or other == r.id:
            continue
        r2 = regions[other]
        if float(r.n @ r2.n) > -cos_par or r2.area < 1.0:
            continue
        key = (min(r.id, other), max(r.id, other))
        if key in seen:
            continue
        seen.add(key)
        gap = abs(float((r2.centroid - r.centroid) @ r.n))
        if gap < MIN_DEPTH:
            continue
        q = p + r.n * gap
        mid = (p + q) * 0.5
        if any(_inside_feature(g, mid) for g in feats):
            continue
        u, _ = plane_axes(r.n)
        out.append(_feature("hole", "gap", gap, gap, mid, r.n, u,
                            np.asarray([p, q]), source="gap",
                            wall_area=min(r.area, r2.area)))
    out.sort(key=lambda f: -f["wall_area"])
    return out[:40]


def _inside_feature(f, p):
    if f["kind"] == "raised":
        return False
    d = p - f["centre"]
    along = float(d @ f["n"])
    w, h = f["mouth"] or (f["w"], f["h"])
    if f["shape"] in ("rect", "shape"):
        if (abs(float(d @ f["axis"])) > 0.55 * w + 0.1
                or abs(float(d @ np.cross(f["n"], f["axis"]))) > 0.55 * h + 0.1):
            return False
    elif float(np.linalg.norm(d - along * f["n"])) > 0.55 * max(w, h) + 0.1:
        return False
    deep = max(f["depth"] or 0.0, f["walls"] or 0.0, f["behind"] or 0.0)
    if f["through"] and f["walls"] is None:
        deep = 1e9
    tol = 0.05 + 0.02 * deep
    return (-tol <= along <= deep + tol if f["up"]
            else -deep - tol <= along <= tol)


def _candidate_regions(md, label, regions):
    if len(regions) <= MANY_REGIONS:
        return sorted(regions, key=lambda r: -r.area)
    n = len(regions)
    keep = np.array([len(r.tris) >= 6 for r in regions])
    T, nb, N = md.T, md.nb, md.N
    inside = label >= 0
    total, walled = np.zeros(n), np.zeros(n)
    for k in range(3):
        u = nb[:, k]
        us = np.where(u >= 0, u, 0)
        a, b = md.V[T[:, k]], md.V[T[:, (k + 1) % 3]]
        border = inside & ((u < 0) | (label[us] != label))
        length = np.linalg.norm(b - a, axis=1)
        rise = ((md.C[us] - (a + b) * 0.5) * N).sum(axis=1) > 1e-5
        steep = np.abs((N[us] * N).sum(axis=1)) < 0.5
        good = border & (u >= 0) & rise & steep
        total += np.bincount(label[border], weights=length[border],
                             minlength=n)
        walled += np.bincount(label[good], weights=length[good], minlength=n)
    keep |= (total > 0) & (walled >= 0.9 * total)
    return sorted((r for r, k in zip(regions, keep) if k),
                  key=lambda r: -r.area)


def _same(a, b):
    return abs(a - b) <= max(SAME_TOL, 0.02 * max(abs(a), abs(b)))


def _aligned(f, g):
    d = g["centre"] - f["centre"]
    return float(np.linalg.norm(d - (d @ f["n"]) * f["n"]))


def find_features(md, min_size=0.0, seconds=SEARCH_SECONDS):
    label, regions = flat_regions(md)
    deadline = time.perf_counter() + seconds
    partial = False
    feats = []
    for i, r in enumerate(_candidate_regions(md, label, regions)):
        if i % 64 == 0 and time.perf_counter() > deadline:
            partial = True
            break
        loops = region_loops(md, label, r)
        if not loops:
            continue
        u, v = plane_axes(r.n)
        areas = []
        for ids, _ in loops:
            P3 = md.V[ids] - r.centroid
            areas.append(poly_area_centroid(np.c_[P3 @ u, P3 @ v])[0])
        outer = int(np.argmax(areas))
        for i, (ids, across) in enumerate(loops):
            f = _loop_feature(md, label, r, ids, across, i == outer)
            if f is not None:
                feats.append(f)

    for f in feats:
        _narrowest(md, f)
    dead = set()
    for i, f in enumerate(feats):
        if f["source"] != "floor":
            continue
        for j, g in enumerate(feats):
            if (j == i or j in dead or g["source"] != "mouth"
                    or g["kind"] == "raised" or float(f["n"] @ g["n"]) < 0.99):
                continue
            gap = float((g["centre"] - f["centre"]) @ f["n"])
            if not (gap > 0 and _same(gap, f["depth"])
                    and _aligned(f, g) <= max(0.1, 0.05 * g["w"])):
                continue
            reach = g["depth"] if g["kind"] == "pocket" else g["behind"]
            tol = max(SAME_TOL, 0.02 * g["w"])
            if (reach is None or not _same(reach, gap)
                    or f["w"] > g["w"] + tol or f["h"] > g["h"] + tol):
                continue
            g.update(kind="pocket", depth=gap, behind=None)
            if (g["mouth"] is None and (f["w"] < g["w"] or f["h"] < g["h"])
                    and not (_same(f["w"], g["w"]) and _same(f["h"], g["h"]))):
                g["mouth"] = (g["w"], g["h"])
                g["w"], g["h"] = f["w"], f["h"]
            dead.add(i)
            break
    for i, f in enumerate(feats):
        if i in dead or not f["through"] or f["walls"] is None:
            continue
        for j in range(i + 1, len(feats)):
            g = feats[j]
            if (j in dead or not g["through"]
                    or float(f["n"] @ g["n"]) > -0.99
                    or not (_same(f["w"], g["w"]) and _same(f["h"], g["h"]))
                    or _aligned(f, g) > max(0.1, 0.05 * f["w"])):
                continue
            length = abs(float((g["centre"] - f["centre"]) @ f["n"]))
            if _same(length, f["walls"]) or (g["walls"] is not None
                                             and _same(length, g["walls"])):
                f["walls"] = length
                f["mouth"] = f["mouth"] or g["mouth"]
                f["thin"] = None
                f["both_ends"] = True
                dead.add(j)
                break
    feats = [f for i, f in enumerate(feats) if i not in dead]

    for c in ([] if partial else find_round_walls(md)):
        for g in feats:
            if (g["shape"] in ("round", "poly")
                    and (g["kind"] == "raised") == (c["kind"] == "raised")
                    and abs(float(c["n"] @ g["n"])) > 0.99
                    and _aligned(g, c) <= max(0.1, 0.05 * c["w"])
                    and (_same(c["w"], g["w"])
                         or (g["mouth"] and _same(c["w"], g["mouth"][0])))):
                along = float((c["centre"] - g["centre"]) @ g["n"])
                reach = max(g["depth"] or 0, g["walls"] or 0, c["walls"] or 0,
                            c["depth"] or 0) + 0.2
                if abs(along) <= reach:
                    break
        else:
            _narrowest(md, c)
            feats.append(c)
    feats += find_gaps(md, label, regions, feats)

    hidden = [f for f in feats if min(f["w"], f["h"]) < min_size]
    feats = [f for f in feats if min(f["w"], f["h"]) >= min_size]
    feats.sort(key=lambda f: (0 if f["body"] else 2 if f["kind"] == "raised"
                              else 1, f["shape"] == "gap", -f["w"] * f["h"]))
    return feats, len(hidden), partial


def fmt(x):
    s = "%.2f" % x
    return s[:-1] if s.endswith("0") else s


def _dims(f, size=None):
    w, h = size or (f["w"], f["h"])
    if f["shape"] == "gap":
        return fmt(w)
    if f["shape"] == "round":
        return "Ø %s" % fmt(w)
    if f["shape"] == "poly":
        if f["sides"] % 2 == 0:
            return "%d-sided, %s across flats" % (f["sides"], fmt(h))
        return "%d-sided, fits Ø %s" % (f["sides"], fmt(w))
    return "%s × %s" % (fmt(w), fmt(h))


def _name(f):
    if f["shape"] == "gap":
        return "gap between flat walls"
    sq = f["shape"] == "rect" and _same(f["w"], f["h"])
    if f["body"]:
        return "round body"
    shape = {"round": "round ", "poly": "", "shape": "irregular ",
             "rect": "square " if sq else ""}[f["shape"]]
    what = {"hole": "hole" if f["shape"] == "round" else "opening",
            "pocket": "pocket",
            "raised": "post" if f["shape"] == "round" else "raised part"
            }[f["kind"]]
    return shape + what


def describe(f):
    s = "%s %s" % (_name(f), _dims(f))
    if f["shape"] == "gap":
        return s + " wide"
    if f["kind"] == "raised":
        return s + ", %s %s" % (fmt(f["depth"]),
                                "long" if f["body"] else "tall")
    if f["kind"] == "pocket":
        s += ", %s deep" % fmt(f["depth"])
    else:
        if f["through"]:
            s += ", goes through"
        if f["walls"] is not None:
            s += ", walls %s deep" % fmt(f["walls"])
        if f["behind"] is not None:
            s += ", next surface %s in" % fmt(f["behind"])
        if f["thin"] is not None:
            s += " (thinnest %s)" % fmt(f["thin"])
    if f["mouth"]:
        s += ", mouth widens to %s" % _dims(f, f["mouth"])
    if f["note"]:
        s += ", " + f["note"]
    return s


def group_features(feats):
    groups = []
    for f in feats:
        key = describe(f)
        for g in groups:
            if g[0] == key:
                g[1].append(f)
                break
        else:
            groups.append([key, [f]])
    out = []
    for i, (key, fs) in enumerate(groups):
        tag = (chr(65 + i) if i < 26
               else chr(64 + i // 26) + chr(65 + i % 26))
        for f in fs:
            f["tag"] = tag
        out.append((tag, fs))
    return out


def measure_mesh(md, min_size=1.0):
    res = {"outside": None, "groups": [], "hidden": 0, "lines": [],
           "skipped": False, "partial": False}
    regions = None
    feats = []
    if len(md.T) <= MAX_FACES:
        _, regions = flat_regions(md)
        feats, res["hidden"], res["partial"] = find_features(md, min_size)
    else:
        res["skipped"] = True
    out = outside_size(md, regions)
    res["outside"] = out
    res["groups"] = group_features(feats)
    L = res["lines"]
    L.append("OUTSIDE")
    L.append("As it sits: %s × %s × %s mm (X × Y × Z)"
             % tuple(fmt(c) for c in out["aabb"]))
    if out["true"]:
        L.append("Turned straight: %s × %s × %s mm"
                 % tuple(fmt(c) for c in out["true"]))
    def line(tag, fs):
        return "%s  %s%s" % (tag, "%d × " % len(fs) if len(fs) > 1 else "",
                             describe(fs[0]))

    body = [g for g in res["groups"] if g[1][0]["body"]]
    inside = [g for g in res["groups"] if g[1][0]["kind"] != "raised"]
    raised = [g for g in res["groups"]
              if g[1][0]["kind"] == "raised" and not g[1][0]["body"]]
    L.extend(line(*g) for g in body)
    L.append("INSIDE")
    if res["skipped"]:
        L.append("Not searched: over %d faces. Use Click to Measure."
                 % MAX_FACES)
    elif not inside:
        L.append("No holes, pockets or slots%s found. Use Click to Measure "
                 "on a spot." % (" of %s mm or more" % fmt(min_size)
                                 if res["hidden"] else ""))
    L.extend(line(*g) for g in inside)
    if raised:
        L.append("RAISED")
        L.extend(line(*g) for g in raised)
    if res["hidden"]:
        L.append("+ %d narrower than %s mm (not listed: lower Smallest to "
                 "List to see)" % (res["hidden"], fmt(min_size)))
    if res["partial"]:
        L.append("Stopped after %d s: only the biggest flat faces were "
                 "searched." % SEARCH_SECONDS)
    return res


def probe_point(md, point, normal):
    p = np.asarray(point, float)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    eps = max(1e-3, 1e-5 * md.diag)
    return md.ray(p + n * eps, n), md.ray(p - n * eps, -n)


def probe_hover(md, origin, direction, scale):
    o = np.asarray(origin, float) * scale - md.offset
    d = np.asarray(direction, float)
    hit = md.ray_full(o, d)
    if hit is None:
        return None
    p = np.array(hit[0])
    n = md.N[hit[2]]
    if float(n @ d) > 0:
        n = -n
    gap, wall = probe_point(md, p, n)
    pw = (p + md.offset) / scale
    hover = {"p": tuple(pw), "labels": [], "mm": (gap, wall)}
    for mm, key, sign in ((gap, "gap", 1.0), (wall, "wall", -1.0)):
        if mm is None:
            continue
        q = pw + n * (sign * mm / scale)
        hover[key] = [tuple(pw), tuple(q)]
        hover["labels"].append((tuple((pw + q) * 0.5),
                                "%s %s" % (key, fmt(mm)), key))
    return hover


def _box_segments(lo, hi, frame=None):
    c = []
    for i in range(8):
        p = np.array([hi[a] if i >> a & 1 else lo[a] for a in range(3)])
        c.append(p if frame is None else p @ frame)
    return [(c[i], c[j]) for i in range(8) for j in range(i + 1, 8)
            if bin(i ^ j).count("1") == 1]


def measure_selection(ob, scale=1.0):
    ob.update_from_editmode()
    me = ob.data
    nv = len(me.vertices)
    sel = np.empty(nv, bool)
    me.vertices.foreach_get("select", sel)
    if not sel.any():
        raise ValueError("Nothing is selected")
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    mw = np.array(ob.matrix_world, np.float64)
    W = (co.reshape(nv, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]) * scale
    S = W[sel]
    lines, segs, labels = [], [], []
    k = 1.0 / scale

    def seg(a, b, key="sel"):
        segs.append((a * k, b * k, key))

    def lab(pos, text, key="sel"):
        labels.append((pos * k, text, key, 0))

    if len(S) == 2:
        d = S[1] - S[0]
        dist = float(np.linalg.norm(d))
        lines += ["2 POINTS", "Distance: %s mm" % fmt(dist),
                  "Along X %s, Y %s, Z %s" % tuple(fmt(abs(c)) for c in d)]
        seg(S[0], S[1])
        a = S[0].copy()
        for ax in range(3):
            b = a.copy()
            b[ax] = S[1][ax]
            if abs(b[ax] - a[ax]) > 1e-6:
                seg(a, b, "wall")
            a = b
        lab((S[0] + S[1]) * 0.5, fmt(dist))
        return lines, segs, labels

    md = mesh_data_from_object(ob, scale, selected_only=True)
    if md is not None:
        label, regions = flat_regions(md)
        total = float(md.A.sum())
        flat = sum(r.area for r in regions)
        big = [r for r in sorted(regions, key=lambda r: -r.area)
               if r.area >= 0.03 * total]
        if len(big) == 2 and flat >= 0.95 * total:
            a, b = big
            ca, cb = a.centroid + md.offset, b.centroid + md.offset
            dot = float(a.n @ b.n)
            if abs(dot) >= math.cos(math.radians(2.0)):
                dist = abs(float((cb - ca) @ a.n))
                foot = ca + a.n * float((cb - ca) @ a.n)
                lines += ["2 FLAT FACES (parallel)",
                          "Distance apart: %s mm" % fmt(dist)]
                seg(ca, foot)
                lab((ca + foot) * 0.5, fmt(dist))
            else:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
                lines += ["2 FLAT FACES",
                          "Angle between them: %s°" % fmt(180.0 - ang)]
                seg(ca, cb)
                lab((ca + cb) * 0.5, "%s°" % fmt(180.0 - ang))
            return lines, segs, labels
        if len(big) == 1 and flat >= 0.95 * total:
            r = big[0]
            u, v = plane_axes(r.n)
            best = None
            for ids, _ in region_loops(md, label, r):
                P3 = md.V[ids]
                P = np.c_[(P3 - r.centroid) @ u, (P3 - r.centroid) @ v]
                a = poly_area_centroid(P)[0]
                if best is None or a > best[0]:
                    best = (a, P, P3)
            lines += ["1 FLAT FACE"]
            if best is not None:
                sh = classify_shape(best[1])
                lines.append("Size: %s mm" % _dims(
                    {"shape": sh["kind"], "w": sh["w"], "h": sh["h"],
                     "sides": sh["sides"]}))
                P3 = best[2] + md.offset
                for i in range(len(P3)):
                    seg(P3[i], P3[(i + 1) % len(P3)])
            lines.append("Area: %s mm²" % fmt(r.area))
            whole = mesh_data_from_object(ob, scale)
            t = int(r.tris[np.argmax(md.A[r.tris])])
            c3 = md.C[t] + md.offset
            gap, wall = probe_point(whole, c3 - whole.offset, r.n)
            for mm, key, sign, words in (
                    (gap, "gap", 1.0, "Facing surface: %s mm away"),
                    (wall, "wall", -1.0, "Material behind: %s mm thick")):
                if mm is None:
                    continue
                lines.append(words % fmt(mm))
                e = c3 + r.n * (sign * mm)
                seg(c3, e, key)
                lab((c3 + e) * 0.5, fmt(mm), key)
            return lines, segs, labels

    lo, hi = S.min(axis=0), S.max(axis=0)
    lines += ["SELECTED PART (%d points)" % len(S),
              "Size: %s × %s × %s mm (X × Y × Z)"
              % tuple(fmt(c) for c in hi - lo)]
    ne = len(me.edges)
    if ne:
        ev = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(ne, 2)
        es = np.empty(ne, bool)
        me.edges.foreach_get("select", es)
        if es.any():
            ln = np.linalg.norm(W[ev[es, 0]] - W[ev[es, 1]], axis=1)
            lines.append("Selected edges: %s mm in all" % fmt(float(ln.sum())))
            deg = np.bincount(ev[es].ravel(), minlength=nv)
            ring = np.flatnonzero(deg == 2)
            if len(ring) >= 6 and len(ring) == int(es.sum()) == int(sel.sum()):
                Q = W[ring]
                c = Q.mean(axis=0)
                vt = np.linalg.svd(Q - c)[2]
                c2, rad, err = fit_circle((Q - c) @ vt[:2].T)
                if rad > 0 and err <= max(CIRCLE_TOL * rad, CIRCLE_ABS):
                    lines.append("Ring: Ø %s mm" % fmt(2 * rad))
                    c3 = c + c2[0] * vt[0] + c2[1] * vt[1]
                    seg(c3 - vt[0] * rad, c3 + vt[0] * rad)
                    lab(c3, "Ø %s" % fmt(2 * rad))
    for a, b in _box_segments(lo, hi):
        seg(a, b)
    return lines, segs, labels


COLORS = {
    "out":  (0.35, 0.75, 1.0, 0.9),
    "true": (0.78, 0.6, 1.0, 0.9),
    "in":   (1.0, 0.62, 0.1, 1.0),
    "up":   (0.45, 1.0, 0.45, 1.0),
    "gap":  (1.0, 0.9, 0.2, 1.0),
    "wall": (0.4, 0.85, 1.0, 1.0),
    "sel":  (1.0, 0.5, 0.9, 1.0),
}
_WIDTHS = {"out": 1.5, "true": 1.5}
_XRAY = ("gap", "wall", "sel")
_GHOST = 0.28

_store = {"obj": None, "mat_inv": None, "segs": {}, "labels": [],
          "boxes": [], "lines": [], "pins": 0, "hover": None, "ver": 0}
_batches = {"ver": -1, "items": []}
_HANDLES = "vibecut_measure_handles"


def _clear_store():
    _store.update(obj=None, mat_inv=None, segs={}, labels=[], boxes=[],
                  lines=[], pins=0, hover=None, ver=_store["ver"] + 1)


def _add_segs(key, segs):
    _store["segs"].setdefault(key, []).extend(
        (tuple(map(float, a)), tuple(map(float, b))) for a, b in segs)
    _store["ver"] += 1


def _add_label(pos, text, key, prio=1, normal=None):
    _store["labels"].append((tuple(map(float, pos)), text, key, prio,
                             None if normal is None
                             else tuple(map(float, normal))))


def _begin(ob, keep=False):
    if not keep or _store["obj"] != ob.name:
        _clear_store()
    _store["obj"] = ob.name
    _store["mat_inv"] = ob.matrix_world.inverted_safe()
    _ensure_handlers()


def _feature_overlay(f, k, offset, full_label):
    key = "true" if f["body"] else "up" if f["kind"] == "raised" else "in"
    n, ax = f["n"], f["axis"]
    c = (f["centre"] + offset) * k
    P = (f["outline"] + offset) * k
    text = "%s  %s" % (f["tag"], _dims(f)) if full_label else f["tag"]
    facing = (None if f["both_ends"] or f["source"] in ("wall", "gap")
              else n)
    if f["shape"] == "gap":
        a, b = P
        tick = np.linalg.norm(b - a) * 0.12
        _add_segs(key, [(a, b), (a - ax * tick, a + ax * tick),
                        (b - ax * tick, b + ax * tick)])
        _add_label(c, text, key, 1 if full_label else 2)
        return
    P = P + n * max(0.02, 0.01 * min(f["w"], f["h"])) * k
    cal = [(P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
    ay = np.cross(n, ax)
    hw, hh = f["w"] * 0.5 * k, f["h"] * 0.5 * k
    cross = [(c - ax * hw, c + ax * hw)]
    if f["shape"] in ("rect", "shape"):
        cross.append((c - ay * hh, c + ay * hh))
    tick = max(hw, hh) * 0.08
    for a, b in cross:
        d = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        t = np.cross(n, d) * tick
        cal += [(a, b), (a - t, a + t), (b - t, b + t)]
    depth = f["depth"] if f["depth"] is not None else f["walls"]
    if depth is not None:
        e = c + n * ((1.0 if f["up"] else -1.0) * depth * k)
        cal += [(c, e), (e - ax * tick * 2, e + ax * tick * 2),
                (e - ay * tick * 2, e + ay * tick * 2)]
        if f["source"] == "wall":
            cal += [(P[i] + e - c, P[(i + 1) % len(P)] + e - c)
                    for i in range(len(P))]
    _add_segs(key, cal)
    _add_label(c, text, key, 1 if full_label else 2, facing)


def show_model_result(ob, md, res, scale):
    _begin(ob)
    k = 1.0 / scale
    out = res["outside"]
    lo = (out["aabb_min"] + md.offset) * k
    hi = (out["aabb_max"] + md.offset) * k
    _add_segs("out", _box_segments(lo, hi))
    _store["boxes"].append({"lo": tuple(lo), "hi": tuple(hi), "frame": None,
                            "key": "out",
                            "text": [fmt(c) for c in out["aabb"]]})
    if out["true"]:
        F = out["frame"]
        off = F @ md.offset
        lo2 = (out["frame_min"] + off) * k
        hi2 = (out["frame_max"] + off) * k
        _add_segs("true", _box_segments(lo2, hi2, F))
        ext = out["frame_max"] - out["frame_min"]
        _store["boxes"].append({"lo": tuple(lo2), "hi": tuple(hi2),
                                "frame": F.tolist(), "key": "true",
                                "text": [fmt(c) for c in ext]})
    for gi, (tag, fs) in enumerate(res["groups"]):
        full = gi < 4 and len(fs) <= 6
        for f in fs:
            _feature_overlay(f, k, md.offset, full)
    _store["lines"] = list(res["lines"])


def _draw_view():
    st = _store
    hover = st["hover"]
    if not st["segs"] and not hover:
        return
    ob = bpy.data.objects.get(st["obj"]) if st["obj"] else None
    if ob is None or st["mat_inv"] is None:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    if _batches["ver"] != st["ver"]:
        _batches["items"] = [
            (key, batch_for_shader(sh, 'LINES',
                                   {"pos": [p for s in segs for p in s]}))
            for key, segs in st["segs"].items() if segs]
        _batches["ver"] = st["ver"]
    ui = bpy.context.preferences.system.ui_scale
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    gpu.matrix.push()
    gpu.matrix.multiply_matrix(ob.matrix_world @ st["mat_inv"])
    sh.bind()
    sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    for depth, strength in (('NONE', _GHOST), ('LESS_EQUAL', 1.0)):
        gpu.state.depth_test_set(depth)
        for key, batch in _batches["items"]:
            col = COLORS[key]
            if key in _XRAY:
                if depth != 'NONE':
                    continue
                strength_k = 1.0
            else:
                strength_k = strength
            sh.uniform_float("lineWidth", _WIDTHS.get(key, 2.5) * ui)
            sh.uniform_float("color", (col[0], col[1], col[2],
                                       col[3] * strength_k))
            batch.draw(sh)
    gpu.state.depth_test_set('NONE')
    if hover:
        sh.uniform_float("lineWidth", 3.5 * ui)
        for key in ("gap", "wall"):
            if hover.get(key):
                sh.uniform_float("color", COLORS[key])
                batch_for_shader(sh, 'LINES', {"pos": hover[key]}).draw(sh)
    gpu.matrix.pop()
    gpu.state.blend_set('NONE')


def _box_labels(box, M, to2d):
    lo, hi = np.array(box["lo"]), np.array(box["hi"])
    F = None if box["frame"] is None else np.array(box["frame"])

    def world(p):
        return M @ Vector(p if F is None else p @ F)

    def corner(bits):
        return world(np.array([hi[a] if bits >> a & 1 else lo[a]
                               for a in range(3)]))
    mid = to2d(world((lo + hi) * 0.5))
    out = []
    if mid is None:
        return out
    for axis in range(3):
        best = None
        for bits in range(8):
            if bits >> axis & 1:
                continue
            a, b = to2d(corner(bits)), to2d(corner(bits | 1 << axis))
            if a is None or b is None:
                continue
            m = (a + b) * 0.5
            d = (m - mid).length
            if best is None or d > best[0]:
                best = (d, m)
        if best is not None:
            push = ((best[1] - mid).normalized() * 14.0 if best[0] > 1e-6
                    else Vector((0.0, 0.0)))
            out.append((best[1] + push, box["text"][axis], box["key"], 0))
    return out


def _draw_px():
    st = _store
    hover = st["hover"]
    if not st["labels"] and not st["boxes"] and not hover:
        return
    ob = bpy.data.objects.get(st["obj"]) if st["obj"] else None
    ctx = bpy.context
    region, rv3d = ctx.region, ctx.region_data
    if ob is None or st["mat_inv"] is None or rv3d is None:
        return
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    M = ob.matrix_world @ st["mat_inv"]

    def to2d(p):
        return location_3d_to_region_2d(region, rv3d, p)

    items = []
    for box in st["boxes"]:
        items += _box_labels(box, M, to2d)
    R = M.to_3x3()
    eye = rv3d.view_matrix.inverted().translation
    look = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
    for pos, text, key, prio, normal in st["labels"]:
        p = M @ Vector(pos)
        if normal is not None:
            to_eye = (eye - p) if rv3d.is_perspective else -look
            if (R @ Vector(normal)).dot(to_eye) <= 0.0:
                continue
        xy = to2d(p)
        if xy is not None:
            items.append((xy, text, key, prio))
    if hover:
        for pos, text, key in hover.get("labels", ()):
            xy = to2d(M @ Vector(pos))
            if xy is not None:
                items.append((xy, text, key, -1))
    if not items:
        return
    ui = ctx.preferences.system.ui_scale
    pad = 4.0 * ui
    font = 0
    blf.size(font, 13.0 * ui)
    items.sort(key=lambda it: it[3])
    placed = []
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    for xy, text, key, prio in items:
        w, h = blf.dimensions(font, text)
        x, y = xy[0] - w * 0.5, xy[1] - h * 0.5
        for _ in range(6):
            box = (x - pad, y - pad, x + w + pad, y + h + pad)
            if not any(box[0] < q[2] and box[2] > q[0]
                       and box[1] < q[3] and box[3] > q[1] for q in placed):
                break
            y -= h + 2 * pad + 1
        else:
            continue
        placed.append(box)
        sh.bind()
        sh.uniform_float("color", (0.05, 0.05, 0.05, 0.8))
        batch_for_shader(sh, 'TRIS', {"pos": [
            (box[0], box[1]), (box[2], box[1]), (box[2], box[3]),
            (box[0], box[1]), (box[2], box[3]), (box[0], box[3])]}).draw(sh)
        col = COLORS[key]
        blf.position(font, x, y, 0)
        blf.color(font, col[0], col[1], col[2], 1.0)
        blf.draw(font, text)
    gpu.state.blend_set('NONE')


def _remove_handlers():
    for h in bpy.app.driver_namespace.pop(_HANDLES, ()):
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
        except Exception:
            pass


def _ensure_handlers():
    ns = bpy.app.driver_namespace
    if ns.get(_HANDLES) or bpy.app.background:
        return
    ns[_HANDLES] = [
        bpy.types.SpaceView3D.draw_handler_add(
            _draw_view, (), 'WINDOW', 'POST_VIEW'),
        bpy.types.SpaceView3D.draw_handler_add(
            _draw_px, (), 'WINDOW', 'POST_PIXEL'),
    ]


def _redraw(ctx):
    wm = ctx.window_manager
    for win in (wm.windows if wm else ()):
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _mesh_poll(ctx, edit_only=False):
    ob = ctx.active_object
    if ob is None or ob.type != 'MESH':
        return False
    return ctx.mode == 'EDIT_MESH' or (not edit_only and ctx.mode == 'OBJECT')


class VIBECUT_OT_measure_model(bpy.types.Operator):
    """Measure the whole model: its outside size and every hole, opening,
    pocket, slot and raised part it can find. Each one is drawn in the
    viewport with a letter and listed here"""
    bl_idname = "vibecut.measure_model"
    bl_label = "Measure Model"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        return _mesh_poll(ctx)

    def execute(self, ctx):
        ob = ctx.active_object
        scale = mm_per_unit(ctx.scene)
        md = mesh_data_from_object(ob, scale)
        if md is None:
            self.report({'WARNING'}, "This mesh has no faces to measure")
            return {'CANCELLED'}
        if ctx.window is not None:
            ctx.window.cursor_set('WAIT')
        try:
            res = measure_mesh(md, ctx.scene.vibecut_measure_min)
        finally:
            if ctx.window is not None:
                ctx.window.cursor_set('DEFAULT')
        show_model_result(ob, md, res, scale)
        _redraw(ctx)
        n = sum(len(fs) for _, fs in res["groups"])
        self.report({'INFO'}, "Measured: %s × %s × %s mm, %d feature(s)"
                    % (tuple(fmt(c) for c in res["outside"]["aabb"]) + (n,)))
        return {'FINISHED'}


class VIBECUT_OT_measure_selection(bpy.types.Operator):
    """Measure what is selected: 2 points = distance, 2 flat faces = how
    far apart (or the angle), 1 flat face = its size, the gap in front of
    it and the wall behind it, anything else = the size of the selection"""
    bl_idname = "vibecut.measure_selection"
    bl_label = "Measure Selection"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        return _mesh_poll(ctx, edit_only=True)

    def execute(self, ctx):
        ob = ctx.active_object
        try:
            lines, segs, labels = measure_selection(ob, mm_per_unit(ctx.scene))
        except ValueError as e:
            self.report({'WARNING'}, str(e))
            return {'CANCELLED'}
        _begin(ob)
        for a, b, key in segs:
            _add_segs(key, [(a, b)])
        for pos, text, key, prio in labels:
            _add_label(pos, text, key, prio)
        _store["lines"] = lines
        _redraw(ctx)
        self.report({'INFO'}, ". ".join(lines[1:3]))
        return {'FINISHED'}


class VIBECUT_OT_measure_clear(bpy.types.Operator):
    """Remove the measurements from the viewport and from this list"""
    bl_idname = "vibecut.measure_clear"
    bl_label = "Clear"
    bl_options = {'REGISTER'}

    def execute(self, ctx):
        _clear_store()
        _remove_handlers()
        _redraw(ctx)
        return {'FINISHED'}


class VIBECUT_OT_measure_copy(bpy.types.Operator):
    """Copy the list of measurements as text"""
    bl_idname = "vibecut.measure_copy"
    bl_label = "Copy"
    bl_options = {'REGISTER'}

    def execute(self, ctx):
        ctx.window_manager.clipboard = "\n".join(_store["lines"])
        self.report({'INFO'}, "Measurements copied")
        return {'FINISHED'}


_NAV_EVENTS = {
    'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'MIDDLEMOUSE', 'WHEELUPMOUSE',
    'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE',
    'MOUSESMARTZOOM', 'TIMER', 'TIMER_REPORT', 'TIMERREGION',
    'NDOF_MOTION', 'WINDOW_DEACTIVATE',
    'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_CTRL', 'RIGHT_CTRL', 'LEFT_ALT',
    'RIGHT_ALT', 'OSKEY',
}


class VIBECUT_OT_measure_probe(bpy.types.Operator):
    """Move the mouse over the model: yellow = the gap in front of that
    spot (the width of a hole or slot), blue = the material behind it (wall
    thickness). Click to keep a measurement. Right-click or Esc to stop"""
    bl_idname = "vibecut.measure_probe"
    bl_label = "Click to Measure"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        return (_mesh_poll(ctx, edit_only=True)
                and ctx.area is not None and ctx.area.type == 'VIEW_3D')

    def invoke(self, ctx, event):
        wm = ctx.window_manager
        if wm.vibecut_mp_running and bpy.app.driver_namespace.get(_HANDLES):
            wm.vibecut_mp_stop = True
            return {'CANCELLED'}
        ob = ctx.active_object
        self._obj_name = ob.name
        self._scale = mm_per_unit(ctx.scene)
        self._swallow = False
        self._dirty = False
        self._sig = mesh_signature(ob)
        self._md = mesh_data_from_object(ob, self._scale, weld=False)
        if self._md is None:
            self.report({'WARNING'}, "This mesh has no faces to measure")
            return {'CANCELLED'}
        _begin(ob, keep=True)
        wm.vibecut_mp_running = True
        wm.vibecut_mp_stop = False
        ctx.area.header_text_set(
            "Click to Measure:  yellow = gap in front, blue = wall behind   "
            "|   Click: keep it   |   Right-click / Esc: done")
        ctx.window.cursor_modal_set('CROSSHAIR')
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, ctx, event):
        try:
            return self._modal(ctx, event)
        except Exception as e:
            self._finish(ctx)
            self.report({'ERROR'}, "Click to Measure stopped: %s" % e)
            return {'CANCELLED'}

    def _modal(self, ctx, event):
        ob = ctx.active_object
        if (ctx.window_manager.vibecut_mp_stop or ctx.area is None
                or ctx.mode != 'EDIT_MESH' or ob is None
                or ob.name != self._obj_name):
            return self._finish(ctx)
        if event.type == 'ESC' and event.value == 'PRESS':
            return self._finish(ctx)
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self._hover_at(ctx, event)
            return {'PASS_THROUGH'}
        region, rv3d, mouse = self._viewport_under(ctx, event)
        if event.type == 'RIGHTMOUSE' and region is not None:
            if event.value == 'PRESS':
                return self._finish(ctx)
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE':
            if event.value in {'PRESS', 'DOUBLE_CLICK'} and region is not None:
                self._hover_at(ctx, event)
                if self._pin():
                    self._swallow = True
                    _redraw(ctx)
                    return {'RUNNING_MODAL'}
            elif self._swallow:
                if event.value == 'RELEASE':
                    self._swallow = False
                return {'RUNNING_MODAL'}
        if event.type not in _NAV_EVENTS:
            self._dirty = True
            _store["hover"] = None
            ctx.area.tag_redraw()
        return {'PASS_THROUGH'}

    def cancel(self, ctx):
        self._finish(ctx)

    def _finish(self, ctx):
        _store["hover"] = None
        wm = ctx.window_manager
        wm.vibecut_mp_running = False
        wm.vibecut_mp_stop = False
        if ctx.window is not None:
            ctx.window.cursor_modal_restore()
        if ctx.area is not None:
            ctx.area.header_text_set(None)
        _redraw(ctx)
        return {'FINISHED'}

    @staticmethod
    def _viewport_under(ctx, event):
        x, y = event.mouse_x, event.mouse_y
        windows = []
        for r in ctx.area.regions:
            if not (r.x <= x < r.x + r.width and r.y <= y < r.y + r.height):
                continue
            if r.type != 'WINDOW':
                return None, None, None
            windows.append(r)
        if not windows or windows[0].data is None:
            return None, None, None
        r = windows[0]
        return r, r.data, (x - r.x, y - r.y)

    def _hover_at(self, ctx, event):
        from bpy_extras.view3d_utils import (region_2d_to_origin_3d,
                                             region_2d_to_vector_3d)
        region, rv3d, mouse = self._viewport_under(ctx, event)
        hover = None
        if region is not None:
            if self._dirty:
                self._dirty = False
                sig = mesh_signature(ctx.active_object)
                if sig != self._sig:
                    self._sig = sig
                    self._md = mesh_data_from_object(
                        ctx.active_object, self._scale, weld=False)
            md = self._md
            if md is not None:
                d = region_2d_to_vector_3d(region, rv3d, mouse).normalized()
                o = region_2d_to_origin_3d(region, rv3d, mouse)
                if not rv3d.is_perspective:
                    o = o - d * (md.diag / self._scale * 4.0 + 1.0)
                hover = probe_hover(md, o, d, self._scale)
        if hover != _store["hover"]:
            _store["hover"] = hover
            ctx.area.tag_redraw()

    def _pin(self):
        h = _store["hover"]
        if not h or (h["mm"][0] is None and h["mm"][1] is None):
            return False
        _store["pins"] += 1
        tag = "P%d" % _store["pins"]
        words = []
        for key, mm in (("gap", h["mm"][0]), ("wall", h["mm"][1])):
            if mm is None:
                continue
            a, b = h[key]
            _add_segs(key, [(a, b)])
            _add_label((np.array(a) + np.array(b)) * 0.5,
                       "%s  %s" % (tag, fmt(mm)), key, 1)
            words.append("%s %s mm" % (key, fmt(mm)))
        if _store["pins"] == 1:
            _store["lines"].append("CLICKED")
        _store["lines"].append("%s  %s" % (tag, ", ".join(words)))
        return True


def _wrap(text, width=34):
    out, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            out.append(cur)
            cur = "     " + word
        else:
            cur = word if not cur else cur + " " + word
    return out + [cur]


class VIBECUT_PT_quick_measure(bpy.types.Panel):
    """Measure the outside and the inside of a model"""
    bl_label = "Measure"
    bl_idname = "VIBECUT_PT_quick_measure"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "VibeCut"
    bl_parent_id = "VIBECUT_PT_quick"

    def draw_header(self, ctx):
        self.layout.label(icon='DRIVER_DISTANCE')

    def draw(self, ctx):
        L = self.layout
        wm = ctx.window_manager
        c = L.column(align=True)
        c.scale_y = 1.3
        c.operator("vibecut.measure_model", icon='DRIVER_DISTANCE')
        c = L.column(align=True)
        c.enabled = ctx.mode == 'EDIT_MESH'
        c.operator("vibecut.measure_selection", icon='RESTRICT_SELECT_OFF')
        if getattr(wm, "vibecut_mp_running", False):
            c.operator("vibecut.measure_probe", text="Stop Click to Measure",
                       icon='CANCEL', depress=True)
        else:
            c.operator("vibecut.measure_probe", icon='EYEDROPPER')
        L.prop(ctx.scene, "vibecut_measure_min")
        lines = _store["lines"]
        if not lines:
            cap = L.column(align=True)
            cap.scale_y = 0.8
            cap.label(text="Blue box = outside size.")
            cap.label(text="Orange = holes, pockets, slots.")
            cap.label(text="Letters match the list here.")
            return
        col = L.box().column(align=True)
        col.scale_y = 0.8
        for line in lines:
            if line.isupper() or line.startswith(("1 ", "2 ", "SELECTED")):
                col.label(text=line.capitalize(), icon='DOT')
                continue
            for part in _wrap(line):
                col.label(text=part)
        r = L.row(align=True)
        r.operator("vibecut.measure_copy", icon='COPYDOWN')
        r.operator("vibecut.measure_clear", icon='X')


classes = (
    VIBECUT_OT_measure_model,
    VIBECUT_OT_measure_selection,
    VIBECUT_OT_measure_probe,
    VIBECUT_OT_measure_clear,
    VIBECUT_OT_measure_copy,
    VIBECUT_PT_quick_measure,
)


def register():
    _remove_handlers()
    bpy.types.Scene.vibecut_measure_min = bpy.props.FloatProperty(
        name="Smallest to List", default=1.0, min=0.0, soft_max=20.0,
        precision=1,
        description="Holes, pockets and slots narrower than this (mm) are "
                    "counted but not listed or drawn")
    W = bpy.types.WindowManager
    W.vibecut_mp_running = bpy.props.BoolProperty(options={'SKIP_SAVE'})
    W.vibecut_mp_stop = bpy.props.BoolProperty(options={'SKIP_SAVE'})
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    _remove_handlers()
    _clear_store()
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    del bpy.types.WindowManager.vibecut_mp_stop
    del bpy.types.WindowManager.vibecut_mp_running
    del bpy.types.Scene.vibecut_measure_min
