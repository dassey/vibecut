import numpy as np

EPS = 1e-9


def weld(V, T):
    lo = V.min(0)
    span = float((V.max(0) - lo).max()) or 1.0
    q = np.round((V - lo) / span * (2 ** 20 - 1)).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    T2 = inv[T]
    keep = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    return V[first].astype(np.float64), T2[keep], keep


def adjacency(T, n_v):
    a = T.ravel()
    b = T[:, [1, 2, 0]].ravel()
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo.astype(np.int64) * np.int64(n_v) + hi
    fid = np.repeat(np.arange(len(T), dtype=np.int64), 3)
    order = np.argsort(key, kind="stable")
    key, fid = key[order], fid[order]
    same = key[1:] == key[:-1]
    pairs = np.stack([fid[:-1][same], fid[1:][same]], 1)
    k = key[1:][same]
    ev = np.stack([k // n_v, k % n_v], 1)
    return pairs, ev


def components(n, pairs):
    p = np.arange(n, dtype=np.int64)
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        while len(a):
            pa, pb = p[a], p[b]
            m = pa != pb
            if not m.any():
                break
            a, b, pa, pb = a[m], b[m], pa[m], pb[m]
            np.minimum.at(p, np.maximum(pa, pb), np.minimum(pa, pb))
            while True:
                pp = p[p]
                if np.array_equal(pp, p):
                    break
                p = pp
    _, lab = np.unique(p, return_inverse=True)
    return lab


def face_neighbors(n_f, pairs):
    nb = np.full((n_f, 3), -1, dtype=np.int64)
    if not len(pairs):
        return nb
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    start = np.r_[0, np.nonzero(src[1:] != src[:-1])[0] + 1]
    rank = np.arange(len(src)) - np.repeat(start, np.diff(np.r_[start, len(src)]))
    ok = rank < 3
    nb[src[ok], rank[ok]] = dst[ok]
    return nb


def tri_area(V, T):
    return 0.5 * np.linalg.norm(
        np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def smooth_labels(L, pairs, iters=3):
    nb = face_neighbors(len(L), pairs)
    L = L.copy()
    for _ in range(iters):
        ln = np.where(nb >= 0, L[np.maximum(nb, 0)], -1)
        a, b, c = ln[:, 0], ln[:, 1], ln[:, 2]
        tgt = np.where((a == b) & (a >= 0), a,
                       np.where((a == c) & (a >= 0), a,
                                np.where((b == c) & (b >= 0), b, -1)))
        flip = (tgt >= 0) & (tgt != L)
        if not flip.any():
            break
        L[flip] = tgt[flip]
    return L


def clean_islands(L, area, pairs, min_frac=0.003, rounds=10):
    L = L.astype(np.int64).copy()
    total = float(area.sum()) or 1.0
    n = len(L)
    for _ in range(rounds):
        same = L[pairs[:, 0]] == L[pairs[:, 1]]
        isl = components(n, pairs[same])
        k = int(isl.max()) + 1
        ia = np.bincount(isl, weights=area, minlength=k)
        il = np.zeros(k, dtype=np.int64)
        il[isl] = L
        order = np.lexsort((-ia, il))
        first = np.r_[True, il[order][1:] != il[order][:-1]]
        main = np.zeros(k, dtype=bool)
        main[order[first]] = True
        small = ~main & (ia < min_frac * total)
        if not small.any():
            break
        cp = pairs[~same]
        i0, i1 = isl[cp[:, 0]], isl[cp[:, 1]]
        src = np.concatenate([i0, i1])
        dst = np.concatenate([i1, i0])
        m = small[src] & (~small[dst] | (ia[dst] > ia[src]))
        src, dst = src[m], dst[m]
        if not len(src):
            break
        key = src * np.int64(k) + dst
        uk, cnt = np.unique(key, return_counts=True)
        us, ud = uk // k, uk % k
        o = np.lexsort((-cnt, us))
        us, ud = us[o], ud[o]
        f = np.r_[True, us[1:] != us[:-1]]
        new_il = il.copy()
        new_il[us[f]] = il[ud[f]]
        L = new_il[isl]
    same = L[pairs[:, 0]] == L[pairs[:, 1]]
    isl = components(n, pairs[same])
    k = int(isl.max()) + 1
    ia = np.bincount(isl, weights=area, minlength=k)
    il = np.zeros(k, dtype=np.int64)
    il[isl] = L
    order = np.lexsort((-ia, il))
    first = np.r_[True, il[order][1:] != il[order][:-1]]
    new_il = il.copy()
    extra = order[~first]
    new_il[extra] = int(L.max()) + 1 + np.arange(len(extra))
    return new_il[isl]


def _walk(a, b):
    nxt = {}
    for x, y in zip(a.tolist(), b.tolist()):
        nxt.setdefault(x, []).append(y)
    loops = []
    left = 0
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        cur = start
        ok = False
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            y = outs.pop()
            if not outs:
                del nxt[cur]
            if y == start:
                ok = True
                break
            loop.append(y)
            cur = y
        if ok and len(loop) >= 3:
            loops.append(np.array(loop, dtype=np.int64))
        else:
            left += len(loop)
    return loops, left


def part_loops(T, L, p):
    Tp = T[L == p]
    if not len(Tp):
        return [], 0
    a = Tp.ravel()
    b = Tp[:, [1, 2, 0]].ravel()
    nv = np.int64(int(Tp.max()) + 1)
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    border = cnt[inv] == 1
    return _walk(a[border], b[border])


def across_labels(T, L, p, ea, eb):
    nv = np.int64(max(int(T.max()), int(ea.max()), int(eb.max())) + 1)
    mark = np.zeros(nv, dtype=bool)
    mark[ea] = True
    mark[eb] = True
    cand = np.nonzero((L != p) & (mark[T].sum(1) >= 2))[0]
    if not len(cand):
        return np.full(len(ea), -1, dtype=np.int64)
    Tc = T[cand]
    ha = Tc.ravel()
    hb = Tc[:, [1, 2, 0]].ravel()
    hl = np.repeat(L[cand], 3)
    hk = hb.astype(np.int64) * nv + ha
    order = np.argsort(hk)
    hk_s = hk[order]
    ek = ea.astype(np.int64) * nv + eb
    pos = np.minimum(np.searchsorted(hk_s, ek), len(hk_s) - 1)
    return np.where(hk_s[pos] == ek, hl[order][pos], -1)


def across_tris(T, L, p, ea, eb):
    nv = np.int64(max(int(T.max()), int(ea.max()), int(eb.max())) + 1)
    mark = np.zeros(nv, dtype=bool)
    mark[ea] = True
    mark[eb] = True
    cand = np.nonzero((L != p) & (mark[T].sum(1) >= 2))[0]
    none = np.full(len(ea), -1, dtype=np.int64)
    if not len(cand):
        return none, none
    Tc = T[cand]
    hk = Tc[:, [1, 2, 0]].ravel().astype(np.int64) * nv + Tc.ravel()
    order = np.argsort(hk)
    hk_s = hk[order]
    ek = ea.astype(np.int64) * nv + eb
    pos = np.minimum(np.searchsorted(hk_s, ek), len(hk_s) - 1)
    tri = np.repeat(cand, 3)[order][pos]
    ok = hk_s[pos] == ek
    return np.where(ok, L[tri], -1), np.where(ok, tri, -1)


def cap_receivers(V, T, ea, eb, el, et, n_p, share=0.25):
    known = el >= 0
    if not known.any():
        return known
    A, B = V[ea[known]], V[eb[known]]
    mid = (A + B) * 0.5
    d = V[T[et[known]]].mean(1) - mid
    sin = -(d @ n_p) / np.maximum(np.linalg.norm(d, axis=1), EPS)
    ln = np.linalg.norm(B - A, axis=1)
    labs, inv = np.unique(el[known], return_inverse=True)
    if len(labs) == 1:
        return known
    score = np.bincount(inv, weights=ln * np.maximum(sin, 0.0), minlength=len(labs))
    if score.sum() <= 0:
        score = np.bincount(inv, weights=ln, minlength=len(labs))
    good = score >= share * score.sum()
    if not good.any():
        good[np.argmax(score)] = True
    out = np.zeros(len(el), dtype=bool)
    out[np.nonzero(known)[0]] = good[inv]
    return out


def loop_plane(V, loop):
    P = V[loop]
    Q = np.roll(P, -1, 0)
    seg = np.linalg.norm(Q - P, axis=1)
    mid = (P + Q) * 0.5
    c = (mid * seg[:, None]).sum(0) / max(seg.sum(), EPS)
    X = (mid - c) * np.sqrt(seg)[:, None]
    n = np.linalg.svd(X, full_matrices=False)[2][-1]
    av = np.cross(P - c, Q - c).sum(0)
    if av @ n < 0:
        n = -n
    rad = np.linalg.norm(P - c, axis=1)
    dev = float(np.abs((P - c) @ n).max())
    return c, n, float(rad.mean()), dev, float(rad.max())


def planarize(V, T, L, loop, p, max_dev=0.6, clear=True):
    c, n, R, dev, rmax = loop_plane(V, loop)
    if R <= EPS or dev > max_dev * R:
        return V, T, L, False, None
    reach = rmax * 1.3 + dev
    near_v = ((V - c) ** 2).sum(1) < reach * reach
    sub = np.nonzero(near_v[T].all(1))[0]
    if len(sub) < 4:
        return V, T, L, False, None
    Ts = T[sub]
    uv, inv = np.unique(Ts, return_inverse=True)
    Tc = inv.reshape(-1, 3)
    d = (V[uv] - c) @ n
    fd = d[Tc]
    is_p = L[sub] == p
    if not is_p.any() or is_p.all():
        return V, T, L, False, None
    if fd[is_p].mean() < fd[~is_p].mean():
        n, d, fd = -n, -d, -fd
    e01 = np.linalg.norm(V[Ts[:, 0]] - V[Ts[:, 1]], axis=1)
    tol = 0.15 * float(np.median(e01))
    on_loop = np.zeros(len(uv), dtype=bool)
    lp_c = np.minimum(np.searchsorted(uv, loop), len(uv) - 1)
    on_loop[lp_c[uv[lp_c] == loop]] = True
    if not on_loop.any():
        return V, T, L, False, None
    lo_d, hi_d = float(d[on_loop].min()), float(d[on_loop].max())
    if clear and hi_d + tol <= 0.2 * R:
        off = hi_d + tol
        c = c + n * off
        d = d - off
        fd = fd - off
        lo_d, hi_d = lo_d - off, hi_d - off
    cand = (fd.min(1) <= max(hi_d, 0.0) + tol) & (fd.max(1) >= min(lo_d, 0.0) - tol)
    ci = np.nonzero(cand)[0]
    if len(ci) < 4:
        return V, T, L, False, None
    pr, _ = adjacency(Tc[ci], len(uv))
    comp = components(len(ci), pr)
    seed = on_loop[Tc[ci]].sum(1) >= 2
    if not seed.any():
        return V, T, L, False, None
    keep_c = np.zeros(int(comp.max()) + 1, dtype=bool)
    keep_c[comp[seed]] = True
    roi = ci[keep_c[comp]]

    rv = np.unique(Tc[roi])
    snap = rv[np.abs(d[rv]) < tol]
    Vn = V
    if len(snap):
        Vn = V.copy()
        Vn[uv[snap]] -= d[snap][:, None] * n
        d = d.copy()
        d[snap] = 0.0

    while True:
        tr = Tc[roi]
        a = tr.ravel()
        b = tr[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b).astype(np.int64) * len(uv) + np.maximum(a, b)
        _, ki, cnt = np.unique(key, return_inverse=True, return_counts=True)
        bad = ((cnt[ki] == 1) & ((d[a] * d[b]) < 0)).reshape(-1, 3).any(1)
        if not bad.any():
            break
        roi = roi[~bad]
        if len(roi) < 4:
            return V, T, L, False, None

    gi = sub[roi]
    tri = T[gi]
    sg = np.sign(d[Tc[roi]]).astype(np.int64)
    npos = (sg > 0).sum(1)
    nneg = (sg < 0).sum(1)
    nzero = (sg == 0).sum(1)
    UNK = -1
    Lnew = L.copy()
    old = L[gi]

    def side_label(sign, parent):
        return np.where(sign > 0, p, np.where(parent == p, UNK, parent))

    plus = (npos > 0) & (nneg == 0)
    minus = (nneg > 0) & (npos == 0)
    Lnew[gi[plus]] = p
    Lnew[gi[minus]] = side_label(-1, old[minus])
    cross = (npos > 0) & (nneg > 0)
    nv = len(Vn)
    T2 = T
    n_old = len(T)
    par = np.arange(n_old, dtype=np.int64)
    if cross.any():
        d_full = np.zeros(nv)
        d_full[uv] = d
        ar = np.arange(3)
        A = np.nonzero(cross & (nzero == 1))[0]
        kA = np.argmax(sg[A] == 0, axis=1)
        tA = np.take_along_axis(tri[A], (kA[:, None] + ar) % 3, 1)
        sA = np.take_along_axis(sg[A], (kA[:, None] + ar) % 3, 1)
        B = np.nonzero(cross & (nzero == 0))[0]
        lone = np.where(npos[B] == 1, 1, -1)
        kB = np.argmax(sg[B] == lone[:, None], axis=1)
        tB = np.take_along_axis(tri[B], (kB[:, None] + ar) % 3, 1)

        ei = np.concatenate([tA[:, 1], tB[:, 0], tB[:, 0]])
        ej = np.concatenate([tA[:, 2], tB[:, 1], tB[:, 2]])
        lo, hi = np.minimum(ei, ej), np.maximum(ei, ej)
        key = lo.astype(np.int64) * nv + hi
        uk, kinv = np.unique(key, return_inverse=True)
        ulo, uhi = uk // nv, uk % nv
        t = d_full[ulo] / (d_full[ulo] - d_full[uhi])
        newp = Vn[ulo] + t[:, None] * (Vn[uhi] - Vn[ulo])
        newp -= ((newp - c) @ n)[:, None] * n
        nid = nv + kinv
        mA = nid[:len(A)]
        m1 = nid[len(A):len(A) + len(B)]
        m2 = nid[len(A) + len(B):]
        oA, oB = old[A], old[B]
        T2 = T.copy()
        T2[gi[A]] = np.stack([tA[:, 0], tA[:, 1], mA], 1)
        Lnew[gi[A]] = side_label(sA[:, 1], oA)
        T2[gi[B]] = np.stack([tB[:, 0], m1, m2], 1)
        Lnew[gi[B]] = side_label(lone, oB)
        T2 = np.concatenate([
            T2,
            np.stack([tA[:, 0], mA, tA[:, 2]], 1),
            np.stack([m1, tB[:, 1], tB[:, 2]], 1),
            np.stack([m1, tB[:, 2], m2], 1)])
        Lnew = np.concatenate([Lnew, side_label(sA[:, 2], oA),
                               side_label(-lone, oB), side_label(-lone, oB)])
        Vn = np.concatenate([Vn, newp])
        par = np.concatenate([par, gi[A], gi[B], gi[B]])

    reg = np.concatenate([sub, np.arange(n_old, len(T2))])
    Tr = T2[reg]
    uvr, invr = np.unique(Tr, return_inverse=True)
    Trc = invr.reshape(-1, 3)
    prs, _ = adjacency(Trc, len(uvr))
    lr = Lnew[reg]
    side = lr == p
    if len(prs):
        same = side[prs[:, 0]] == side[prs[:, 1]]
        comp = components(len(reg), prs[same])
        k = int(comp.max()) + 1
        ar_ = tri_area(Vn, Tr)
        ca = np.bincount(comp, weights=ar_, minlength=k)
        cs = np.zeros(k, dtype=bool)
        cs[comp] = side
        a = Trc.ravel()
        b = Trc[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b).astype(np.int64) * len(uvr) + np.maximum(a, b)
        _, ki, cnt = np.unique(key, return_inverse=True, return_counts=True)
        rim_face = (cnt[ki] == 1).reshape(-1, 3).any(1)
        at_rim = np.zeros(k, dtype=bool)
        at_rim[comp[rim_face]] = True
        touched = np.zeros(len(reg), dtype=bool)
        tpos = np.searchsorted(reg[:len(sub)], gi)
        touched[tpos] = True
        touched[len(sub):] = True
        ct = np.zeros(k, dtype=bool)
        ct[comp[touched]] = True
        for sd in (True, False):
            ids = np.nonzero(cs == sd)[0]
            if len(ids) < 2:
                continue
            biggest = ids[np.argmax(ca[ids])]
            for cid in ids:
                if cid == biggest or at_rim[cid] or not ct[cid]:
                    continue
                if ca[cid] > 0.5 * ca[biggest]:
                    continue
                lr[comp == cid] = UNK if sd else p
        for _ in range(200):
            unk = lr == UNK
            if not unk.any():
                break
            la, lb = lr[prs[:, 0]], lr[prs[:, 1]]
            m1_ = (la == UNK) & (lb != UNK) & (lb != p)
            m2_ = (lb == UNK) & (la != UNK) & (la != p)
            if not (m1_.any() or m2_.any()):
                break
            lr[prs[m1_, 0]] = lb[m1_]
            lr[prs[m2_, 1]] = la[m2_]
    unk = lr == UNK
    if unk.any():
        others = lr[(lr != UNK) & (lr != p)]
        if not len(others):
            others = L[(L != p)]
        if not len(others):
            return V, T, L, False, None
        lr[unk] = np.bincount(others).argmax()
    Lnew[reg] = lr
    return Vn, T2, Lnew, True, par


def _frame(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def _inside(pts, poly):
    if len(pts) * len(poly) > 3_000_000:
        step = max(1, 3_000_000 // len(poly))
        return np.concatenate([_inside(pts[i:i + step], poly)
                               for i in range(0, len(pts), step)])
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.count_nonzero(cond & (x < xs), axis=1) % 2) == 1


def _seg_dist(pts, poly):
    if len(pts) * len(poly) > 1_000_000:
        step = max(1, 1_000_000 // len(poly))
        return np.concatenate([_seg_dist(pts[i:i + step], poly)
                               for i in range(0, len(pts), step)])
    a = poly[None]
    b = np.roll(poly, -1, 0)[None]
    p = pts[:, None]
    ab = b - a
    t = ((p - a) * ab).sum(2) / np.maximum((ab * ab).sum(2), EPS)
    t = np.clip(t, 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=2).min(1)


def biggest_circle(loops2d):
    outer = loops2d[0]
    lo, hi = outer.min(0), outer.max(0)
    best_c, best_r = (lo + hi) * 0.5, 0.0
    size = (hi - lo)
    for _ in range(3):
        gx = np.linspace(lo[0], hi[0], 28)
        gy = np.linspace(lo[1], hi[1], 28)
        g = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        ins = _inside(g, outer)
        for h in loops2d[1:]:
            ins &= ~_inside(g, h)
        if not ins.any():
            break
        g = g[ins]
        dist = _seg_dist(g, outer)
        for h in loops2d[1:]:
            dist = np.minimum(dist, _seg_dist(g, h))
        i = int(np.argmax(dist))
        if dist[i] > best_r:
            best_c, best_r = g[i], float(dist[i])
        size = size / 9.0
        lo, hi = best_c - size, best_c + size
    return best_c, best_r


def _cdt(loops2d, scale, extra=None):
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    verts, faces, src = [], [], []
    for li, lp in enumerate(loops2d):
        base = len(verts)
        for vi, pt in enumerate(lp):
            verts.append(Vector((float(pt[0]) / scale, float(pt[1]) / scale)))
            src.append((li, vi))
        faces.append(list(range(base, base + len(lp))))
    if extra is not None:
        for k, pt in enumerate(extra):
            verts.append(Vector((float(pt[0]) / scale, float(pt[1]) / scale)))
            src.append(("S", k))
    out = delaunay_2d_cdt(verts, [], faces, 1, 1e-7, True)
    ov, _, of, orig_v = out[0], out[1], out[2], out[3]
    pts = np.array([(v.x, v.y) for v in ov], dtype=np.float64) * scale
    tris = np.array([f for f in of if len(f) == 3], dtype=np.int64).reshape(-1, 3)
    osrc = [src[o[0]] if len(o) else None for o in orig_v]
    if len(tris) and len(loops2d) > 1:
        nvv = np.int64(len(pts))
        in2out = {}
        for i, o in enumerate(orig_v):
            for k in o:
                in2out[k] = i
        con = []
        base = 0
        for lp in loops2d:
            ids = np.array([in2out.get(base + k, -1) for k in range(len(lp))])
            nx = np.roll(ids, -1)
            okk = (ids >= 0) & (nx >= 0)
            con.append(np.minimum(ids[okk], nx[okk]) * nvv + np.maximum(ids[okk], nx[okk]))
            base += len(lp)
        con = np.unique(np.concatenate(con))
        pr, ev = adjacency(tris, len(pts))
        ek = ev[:, 0] * nvv + ev[:, 1]
        free = ~np.isin(ek, con)
        comp = components(len(tris), pr[free])
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        ar = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                    - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        k = int(comp.max()) + 1
        order = np.lexsort((-ar, comp))
        first = order[np.r_[True, comp[order][1:] != comp[order][:-1]]]
        cen = pts[tris[first]].mean(1)
        cnt = np.zeros(len(first), dtype=np.int64)
        for lp in loops2d:
            cnt += _inside(cen, lp)
        keep_c = np.zeros(k, dtype=bool)
        keep_c[comp[first]] = (cnt % 2) == 1
        tris = tris[keep_c[comp]]
    if len(tris):
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        cw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
              - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
        tris[cw] = tris[cw][:, [0, 2, 1]]
    return pts, tris, osrc


class VertStore:

    def __init__(self, V):
        self.chunks = [V]
        self.n = len(V)

    def add(self, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        ids = np.arange(self.n, self.n + len(pts), dtype=np.int64)
        self.chunks.append(pts)
        self.n += len(pts)
        return ids

    def array(self):
        if len(self.chunks) > 1:
            self.chunks = [np.concatenate(self.chunks)]
        return self.chunks[0]

    def reset(self, V):
        self.chunks = [V]
        self.n = len(V)


def _ring_wall(ids0, ids1):
    a0, a1 = ids0, np.roll(ids0, -1)
    b0, b1 = ids1, np.roll(ids1, -1)
    return np.concatenate([np.stack([a0, a1, b1], 1), np.stack([a0, b1, b0], 1)])


def _disc(ids, center_id):
    return np.stack([np.full(len(ids), center_id), ids, np.roll(ids, -1)], 1)


KB = np.int64(1) << 31


def _ekey(a, b):
    return np.minimum(a, b).astype(np.int64) * KB + np.maximum(a, b)


def _closes(tris, loops):
    if not len(tris):
        return False
    uk, cnt = np.unique(_ekey(tris.ravel(), tris[:, [1, 2, 0]].ravel()),
                        return_counts=True)
    la = np.concatenate(loops)
    lb = np.concatenate([np.roll(l, -1) for l in loops])
    lk = np.unique(_ekey(la, lb))
    if len(lk) != len(la):
        return False
    pos = np.minimum(np.searchsorted(uk, lk), len(uk) - 1)
    if not (uk[pos] == lk).all():
        return False
    is_loop = np.zeros(len(uk), dtype=bool)
    is_loop[pos] = True
    return bool((cnt[is_loop] == 1).all() and (cnt[~is_loop] == 2).all())


def surface_chords(T, loops):
    mark = np.zeros(int(T.max()) + 1, dtype=bool)
    for lp in loops:
        mark[lp[lp < len(mark)]] = True
    cand = T[mark[T].sum(1) >= 2]
    a = cand.ravel()
    b = cand[:, [1, 2, 0]].ravel()
    both = mark[a] & mark[b]
    keys = np.unique(_ekey(a[both], b[both]))
    la = np.concatenate(loops)
    lb = np.concatenate([np.roll(l, -1) for l in loops])
    return keys[~np.isin(keys, _ekey(la, lb))]


def build_cap(store, loops, n_out, ring=None, chords=None, ok=None):
    tried = []

    def passes(res):
        if ok is None:
            return True
        tried.append((ok(res[0]), len(tried), res))
        return tried[-1][0] >= 0.97

    got = _cdt_cap(store, loops, n_out, ring, chords)
    if got is not None and passes(got + ("cdt",)):
        return got + ("cdt",)
    if len(loops) == 1 and (ring is not None or ok is not None):
        got = membrane_cap(store, loops[0], chords, ring, n_out)
        if got is not None:
            res = (got + ("sheet",)) if ring is not None else (got, None, None, "sheet")
            if passes(res):
                return res
    out, rank = [], 0
    for lp in loops:
        tris, kind = _split_cap(store, lp, chords)
        out.append(tris)
        rank = max(rank, ("split", "sheet", "fan").index(kind) if kind != "cdt" else 0)
    res = (np.concatenate(out), None, None, ("split", "sheet", "fan")[rank])
    if passes(res):
        return res
    return max(tried, key=lambda t_: (t_[0], -t_[1]))[2]


def _best_chord(P, neck_only=False):
    n = len(P)
    if n < 8:
        return None
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    cum = np.r_[0.0, np.cumsum(seg)[:-1]]
    tot = float(seg.sum())
    idx = np.unique(np.linspace(0, n, min(n, 320), endpoint=False).astype(np.int64))
    Q, sq = P[idx], cum[idx]
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    A = np.abs(sq[:, None] - sq[None])
    A = np.minimum(A, tot - A)
    gap = np.abs(idx[:, None] - idx[None])
    gap = np.minimum(gap, n - gap)
    score = D / np.maximum(A, EPS)
    score[(gap < 3) | (A < 0.04 * tot)] = np.inf
    neck = score.copy()
    neck[A < 3.0 * D] = np.inf
    if np.isfinite(neck).any():
        score = neck
    elif neck_only:
        return None
    else:
        score[A < 0.2 * tot] = np.inf
        if not np.isfinite(score).any():
            return None
    a, b = np.unravel_index(int(np.argmin(score)), score.shape)
    i, j = sorted((int(idx[a]), int(idx[b])))
    return i, j


def _split_cap(store, lp, chords, depth=0):
    V = store.array()
    n = loop_plane(V, lp)[1]
    got = _cdt_cap(store, [lp], -n, None, chords)
    if got is not None:
        return got[0], "cdt"
    cut = _best_chord(V[lp], neck_only=True) if depth < 10 else None
    if cut is None:
        sheet = membrane_cap(store, lp, chords)
        if sheet is not None:
            return sheet, "sheet"
        cut = _best_chord(V[lp]) if depth < 10 else None
    if cut is not None:
        i, j = cut
        P = V[lp]
        step = float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).mean())
        k = int(np.clip(round(np.linalg.norm(P[j] - P[i]) / max(step, EPS)) - 1, 1, 400))
        t = (np.arange(1, k + 1) / (k + 1.0))[:, None]
        ids = store.add(P[i] * (1 - t) + P[j] * t)
        t1, k1 = _split_cap(store, np.concatenate([lp[i:j + 1], ids[::-1]]), chords, depth + 1)
        t2, k2 = _split_cap(store, np.concatenate([lp[j:], lp[:i + 1], ids]), chords, depth + 1)
        order = ("cdt", "split", "sheet", "fan")
        kind = order[max(1, order.index(k1), order.index(k2))]
        return np.concatenate([t1, t2]), kind
    sheet = membrane_cap(store, lp, chords)
    if sheet is not None:
        return sheet, "sheet"
    cid = store.add(store.array()[lp].mean(0)[None])[0]
    return np.stack([np.full(len(lp), cid), np.roll(lp, -1), lp], 1), "fan"


def _cdt_cap(store, loops, n_out, ring=None, chords=None):
    V = store.array()
    c = V[loops[0]].mean(0)
    e1, e2 = _frame(n_out)
    to2d = lambda P: np.stack([(P - c) @ e1, (P - c) @ e2], 1)
    l2 = [to2d(V[lp]) for lp in loops]
    scale = float(np.abs(l2[0]).max()) or 1.0
    n_loops = len(loops)
    thetas = None
    h0 = 0.0
    if ring is not None:
        thetas = np.linspace(0, 2 * np.pi, ring["segs"], endpoint=False)
        cp = to2d(ring["center3d"][None])[0]
        h0 = float((ring["center3d"] - c) @ n_out)
        l2.append(cp + ring["r"] * np.stack([np.cos(thetas), np.sin(thetas)], 1))
    extra = np.zeros((0, 2))
    for attempt in range(4):
        try:
            pts, tris, src = _cdt(l2, scale, extra if len(extra) else None)
        except Exception:
            tris, src = np.zeros((0, 3), dtype=np.int64), []
        if not len(tris) or any(s_ is None for s_ in src):
            break
        gid = np.full(len(pts), -1, dtype=np.int64)
        circ, stein = {}, []
        for i, s_ in enumerate(src):
            if s_[0] == "S":
                stein.append(i)
            elif s_[0] < n_loops:
                gid[i] = loops[s_[0]][s_[1]]
            else:
                circ[s_[1]] = i
        if ring is not None and len(circ) != ring["segs"]:
            break
        if chords is not None and len(chords):
            a = tris.ravel()
            b = tris[:, [1, 2, 0]].ravel()
            ga, gb = gid[a], gid[b]
            both = (ga >= 0) & (gb >= 0)
            k = _ekey(ga[both], gb[both])
            pos = np.minimum(np.searchsorted(chords, k), len(chords) - 1)
            hit = chords[pos] == k
            if hit.any():
                mid = (pts[a[both][hit]] + pts[b[both][hit]]) * 0.5
                extra = np.concatenate([extra, np.unique(np.round(mid, 9), axis=0)])
                continue
        ring_ids = None
        if ring is not None:
            ci = np.array([circ[k_] for k_ in range(ring["segs"])])
            ring_ids = store.add(c + pts[ci, 0:1] * e1 + pts[ci, 1:2] * e2 + h0 * n_out)
            gid[ci] = ring_ids
        if stein:
            si = np.array(stein)
            gid[si] = store.add(c + pts[si, 0:1] * e1 + pts[si, 1:2] * e2 + h0 * n_out)
        if (gid < 0).any():
            break
        flat = gid[tris]
        border = list(loops) + ([ring_ids[::-1]] if ring_ids is not None else [])
        if _closes(flat, border):
            return flat, ring_ids, thetas
        break
    return None


def membrane_cap(store, loop, chords=None, ring=None, n_out=None):
    V = store.array()
    P = V[loop]
    n = len(loop)
    if n < 3:
        return None
    rho0 = 0.0
    if ring is not None:
        e1, e2 = _frame(n_out)
        c3 = ring["center3d"]
        q = np.stack([(P - c3) @ e1, (P - c3) @ e2], 1)
        rad = np.linalg.norm(q, axis=1)
        if rad.min() < ring["r"] * 1.15:
            return None
        rho0 = float(np.clip(ring["r"] / rad.mean(), 0.04, 0.8))
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    tot = float(seg.sum())
    if not tot > 0:
        return None
    w = np.maximum(seg, 0.25 * tot / n)
    th = np.r_[0.0, np.cumsum(w)[:-1]] / w.sum() * 2 * np.pi
    N = 1 << int(np.ceil(np.log2(max(16, 2 * n))))
    tu = np.arange(N) * (2 * np.pi / N)
    thx = np.r_[th, 2 * np.pi]
    B = np.stack([np.interp(tu, thx, np.r_[P[:, j], P[0, j]]) for j in range(3)], 1)
    C = np.fft.rfft(B, axis=0)
    kk = np.arange(len(C))
    pts2, pos3 = [], []
    m, r, i = n, 1.0, 0
    while True:
        s = 2 * np.pi * r / m
        r_new = r - 0.9 * s
        if r_new < 0.7 * s or r_new <= 0.02 or r_new < rho0 + 0.6 * s:
            break
        if i >= 1:
            m = max(6, int(np.ceil(m * 0.75)))
        r = r_new
        phase = np.pi / m * (i % 2 + 1)
        D = C * (r ** kk * np.exp(1j * kk * phase))[:, None]
        half = m // 2 + 1
        if len(D) >= half:
            D = D[:half]
        else:
            D = np.concatenate([D, np.zeros((half - len(D), 3), dtype=D.dtype)])
        pos3.append(np.fft.irfft(D, m, axis=0) * (m / N))
        a = phase + np.arange(m) * (2 * np.pi / m)
        pts2.append(r * np.stack([np.cos(a), np.sin(a)], 1))
        i += 1
        if i > 200:
            break
    circle = np.stack([np.cos(th), np.sin(th)], 1)
    domain = [circle]
    thetas = ring_pos = None
    if ring is None:
        pts2.append(np.zeros((1, 2)))
        pos3.append((C[0].real / N)[None])
    else:
        phi = np.arctan2(q[:, 1], q[:, 0])
        phi0 = float(np.angle(np.exp(1j * (phi + th)).sum()))
        thetas = np.linspace(0, 2 * np.pi, ring["segs"], endpoint=False)
        cs = np.stack([np.cos(thetas), np.sin(thetas)], 1)
        ring_pos = c3 + ring["r"] * (cs[:, 0:1] * e1 + cs[:, 1:2] * e2)
        domain.append(rho0 * np.stack([np.cos(phi0 - thetas), np.sin(phi0 - thetas)], 1))
    pts2 = np.concatenate(pts2) if pts2 else np.zeros((0, 2))
    pos3 = np.concatenate(pos3) if pos3 else np.zeros((0, 3))
    if ring is not None and len(pts2):
        rr = np.linalg.norm(pts2, axis=1)
        ang = phi0 - np.arctan2(pts2[:, 1], pts2[:, 0])
        wgt = np.clip((1.0 - rr) / (1.0 - rho0), 0.0, 1.0)
        wgt = wgt * wgt * (3 - 2 * wgt)
        radial = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        flat_pos = c3 + (ring["r"] + (rr - rho0)[:, None] / (1.0 - rho0)
                         * (rad.mean() - ring["r"])) * radial
        pos3 = pos3 * (1 - wgt)[:, None] + flat_pos * wgt[:, None]
    try:
        pts, tris, src = _cdt(domain, 1.0, pts2 if len(pts2) else None)
    except Exception:
        return None
    if not len(tris) or any(s_ is None for s_ in src):
        return None
    gid = np.full(len(pts), -1, dtype=np.int64)
    on_loop = np.zeros(len(pts), dtype=bool)
    stein, which, rim = [], [], {}
    for j, s_ in enumerate(src):
        if s_[0] == "S":
            stein.append(j)
            which.append(s_[1])
        elif s_[0] == 1:
            rim[s_[1]] = j
        else:
            gid[j] = loop[s_[1]]
            on_loop[j] = True
    if ring is not None and len(rim) != ring["segs"]:
        return None
    a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()
    both = on_loop[a] & on_loop[b]
    if len(np.unique(_ekey(a[both], b[both]))) != n:
        return None
    n0 = store.n
    used = np.zeros(len(pts), dtype=bool)
    used[tris.ravel()] = True
    st = np.array(stein, dtype=np.int64)
    wh = np.array(which, dtype=np.int64)
    if len(st):
        keep = used[st]
        gid[st[keep]] = store.add(pos3[wh[keep]])
    border = [loop]
    ring_ids = None
    if ring is not None:
        ring_ids = store.add(ring_pos)
        gid[np.array([rim[k_] for k_ in range(ring["segs"])], dtype=np.int64)] = ring_ids
        border.append(ring_ids[::-1])
    flat = gid[tris][:, [0, 2, 1]]
    if (flat < 0).any() or not _closes(flat, border):
        store.chunks = [store.array()[:n0]]
        store.n = n0
        return None
    if ring is not None:
        return flat, ring_ids, thetas
    return flat


def connect_shares(sheet, lab, ea, eb, el):
    if len(np.unique(lab)) < 2:
        return lab
    uv, inv = np.unique(sheet, return_inverse=True)
    loc = inv.reshape(-1, 3)
    pairs, _ = adjacency(loc, len(uv))
    if not len(pairs):
        return lab
    same = lab[pairs[:, 0]] == lab[pairs[:, 1]]
    comp = components(len(loc), pairs[same])
    sk = ea.astype(np.int64) * KB + eb
    order = np.argsort(sk)
    sk_s, el_s = sk[order], el[order]
    tk = (sheet.astype(np.int64) * KB + sheet[:, [1, 2, 0]]).ravel()
    pos = np.minimum(np.searchsorted(sk_s, tk), len(sk_s) - 1)
    hit = sk_s[pos] == tk
    tri_of = np.repeat(np.arange(len(sheet)), 3)
    ok = hit & (el_s[pos] == lab[tri_of])
    anchored = np.zeros(int(comp.max()) + 1, dtype=bool)
    anchored[comp[tri_of[ok]]] = True
    if anchored.all() or not anchored.any():
        return lab
    lab = lab.copy()
    lab[~anchored[comp]] = -1
    for _ in range(2000):
        a, b = lab[pairs[:, 0]], lab[pairs[:, 1]]
        m1, m2 = (a < 0) & (b >= 0), (b < 0) & (a >= 0)
        if not (m1.any() or m2.any()):
            break
        lab[pairs[m1, 0]] = b[m1]
        lab[pairs[m2, 1]] = a[m2]
    if (lab < 0).any():
        lab[lab < 0] = np.bincount(lab[lab >= 0]).argmax()
    return lab


def absorb_islands(V, T, L, p, frac=0.05):
    idx = np.nonzero(L == p)[0]
    if len(idx) < 2:
        return L
    Tp = T[idx]
    uv, inv = np.unique(Tp, return_inverse=True)
    loc = inv.reshape(-1, 3)
    pairs, _ = adjacency(loc, len(uv))
    comp = components(len(loc), pairs)
    if comp.max() == 0:
        return L
    ca = np.bincount(comp, weights=tri_area(V[uv], loc))
    main = int(np.argmax(ca))
    out = L
    for c in np.nonzero(ca < frac * ca[main])[0].tolist():
        sub = idx[comp == c]
        Ts = T[sub]
        a, b = Ts.ravel(), Ts[:, [1, 2, 0]].ravel()
        _, inv2, cnt = np.unique(_ekey(a, b), return_inverse=True, return_counts=True)
        bd = cnt[inv2] == 1
        if not bd.any():
            continue
        el = across_labels(T, L, p, a[bd], b[bd])
        el = el[el >= 0]
        if not len(el):
            continue
        if out is L:
            out = L.copy()
        out[sub] = np.bincount(el).argmax()
    return out


def ball_profiles(rb, cl, snap, steps=12):
    rc = rb + cl
    ro = min(rb * (1.0 - snap), rc * 0.999)
    zc = float(np.sqrt(max(rc * rc - ro * ro, 0.0)))
    zc = min(zc, rb * 0.95)
    def arc(rad):
        th = np.linspace(-np.arcsin(min(1.0, zc / rad)), np.pi / 2, steps + 1)[:-1]
        return [(float(rad * np.cos(t)), float(zc + rad * np.sin(t))) for t in th]
    ball, sock = arc(rb), arc(rc)
    return dict(ball=ball, socket=sock, rb=rb, rc=rc, ro=sock[0][0], rn=ball[0][0],
                zc=zc, top_ball=zc + rb, top_socket=zc + rc)


def plug_tris(store, ring_ids, thetas, c3, e1, e2, n_out, r, depth, sign, chamfer,
              profile=None, mouth=0.0):
    circ = lambda rr, hh: (c3 + n_out * sign * hh + rr * (
        np.cos(thetas)[:, None] * e1 + np.sin(thetas)[:, None] * e2))
    cham = min(chamfer, r * 0.5, depth * 0.5) if sign > 0 else 0.0
    wide = min(mouth, depth * 0.4) if sign < 0 and profile is None else 0.0
    rings = [ring_ids, store.add(circ(r + wide, 0.0))]
    if wide > 0:
        rings.append(store.add(circ(r, wide)))
    if profile is not None:
        rings = [ring_ids] + [store.add(circ(rr, hh)) for rr, hh in profile]
    elif cham > 0:
        rings.append(store.add(circ(r, depth - cham)))
        rings.append(store.add(circ(r - cham, depth)))
    else:
        rings.append(store.add(circ(r, depth)))
    cen = store.add((c3 + n_out * sign * depth)[None])[0]
    return np.concatenate(
        [_ring_wall(rings[i], rings[i + 1]) for i in range(len(rings) - 1)]
        + [_disc(rings[-1], cen)])


def remove_ears(T, L, p, rounds=8):
    L = L.copy()
    for _ in range(rounds):
        changed = False
        idx = np.nonzero(L == p)[0]
        if not len(idx):
            break
        Tp = T[idx]
        a = Tp.ravel()
        b = Tp[:, [1, 2, 0]].ravel()
        k = _ekey(a, b)
        _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        border = (cnt[inv] == 1).reshape(-1, 3)
        ears = np.nonzero(border.sum(1) >= 2)[0]
        if len(ears):
            j = np.argmax(border[ears], axis=1)
            ea = Tp[ears, j]
            eb = Tp[ears, (j + 1) % 3]
            el = across_labels(T, L, p, ea, eb)
            ok = el >= 0
            if ok.any():
                L[idx[ears[ok]]] = el[ok]
                changed = True
                continue
        bk = np.sort(a[border.ravel()].astype(np.int64) * KB + b[border.ravel()])
        if not len(bk):
            break
        mark = np.zeros(int(T.max()) + 1, dtype=bool)
        mark[a[border.ravel()]] = True
        cand = np.nonzero((L != p) & (mark[T].sum(1) >= 2))[0]
        if len(cand):
            Tc = T[cand]
            rk = (Tc[:, [1, 2, 0]].astype(np.int64) * KB + Tc).ravel()
            pos = np.minimum(np.searchsorted(bk, rk), len(bk) - 1)
            on = (bk[pos] == rk).reshape(-1, 3).sum(1) >= 2
            if on.any():
                L[cand[on]] = p
                changed = True
        if not changed:
            break
    return L


def merge_flat_sheets(V, T, L, pairs, thresh=0.85, ev=None):
    L = L.copy()
    for _ in range(4):
        nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]) * 0.5
        k = int(L.max()) + 1
        vec = np.stack([np.bincount(L, weights=nrm[:, j], minlength=k) for j in range(3)], 1)
        tot = np.bincount(L, weights=np.linalg.norm(nrm, axis=1), minlength=k)
        present = np.bincount(L, minlength=k) > 0
        flat = present & (np.linalg.norm(vec, axis=1) > thresh * np.maximum(tot, EPS))
        if not flat.any() or present.sum() < 2:
            break
        la, lb = L[pairs[:, 0]], L[pairs[:, 1]]
        m = la != lb
        if ev is not None and m.any():
            fa, fb = pairs[m, 0], pairs[m, 1]
            ln = np.linalg.norm(V[ev[m, 1]] - V[ev[m, 0]], axis=1)
            na = nrm[fa] / np.maximum(np.linalg.norm(nrm[fa], axis=1), EPS)[:, None]
            nb_ = nrm[fb] / np.maximum(np.linalg.norm(nrm[fb], axis=1), EPS)[:, None]
            out = ((V[T[fb]].mean(1) - V[T[fa]].mean(1)) * na).sum(1) < 0
            edge = ((na * nb_).sum(1) < 0.866) & out
            all_ = np.bincount(la[m], weights=ln, minlength=k) + \
                np.bincount(lb[m], weights=ln, minlength=k)
            sharp = np.bincount(la[m], weights=ln * edge, minlength=k) + \
                np.bincount(lb[m], weights=ln * edge, minlength=k)
            flat &= sharp > 0.5 * np.maximum(all_, EPS)
            if not flat.any():
                break
        src = np.concatenate([la[m], lb[m]])
        dst = np.concatenate([lb[m], la[m]])
        m2 = flat[src]
        if not m2.any():
            break
        key = src[m2] * np.int64(k) + dst[m2]
        uk, cnt = np.unique(key, return_counts=True)
        us, ud = uk // k, uk % k
        o = np.lexsort((-cnt, us))
        us, ud = us[o], ud[o]
        f = np.r_[True, us[1:] != us[:-1]]
        remap = np.arange(k)
        cand_s, cand_d = us[f], ud[f]
        i = int(np.argmax(tot[cand_s]))
        remap[cand_s[i]] = cand_d[i]
        L = remap[L]
    return L


FAIR_SIGMA = 2.0
FAIR_CORNER = 0.35
FAIR_REACH = 1.5
FAIR_RINGS = 12
FAIR_WINDOW = 10
FAIR_SPECK = 0.0005
FAIR_SNAP = 0.12


def seam_chains(T, L, pairs, ev):
    cross = L[pairs[:, 0]] != L[pairs[:, 1]]
    pc, ec = pairs[cross], ev[cross]
    if not len(pc):
        return []
    u, v = ec[:, 0], ec[:, 1]
    Ta = T[pc[:, 0]]
    fwd = ((Ta == u[:, None]) & (np.roll(Ta, -1, axis=1) == v[:, None])).any(1)
    left = np.where(fwd, L[pc[:, 0]], L[pc[:, 1]])
    right = np.where(fwd, L[pc[:, 1]], L[pc[:, 0]])
    sw = left > right
    a, b = np.where(sw, v, u), np.where(sw, u, v)
    lo, hi = np.minimum(left, right), np.maximum(left, right)
    key = lo * (int(L.max()) + 2) + hi
    n = int(max(a.max(), b.max())) + 1
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    kmin = np.full(n, np.iinfo(np.int64).max)
    kmax = np.full(n, -1)
    for x in (a, b):
        np.minimum.at(kmin, x, key)
        np.maximum.at(kmax, x, key)
    junc = (deg != 2) | (kmin != kmax)
    o = np.argsort(key, kind="stable")
    a, b, key, lo, hi = a[o], b[o], key[o], lo[o], hi[o]
    cut = np.nonzero(np.r_[True, key[1:] != key[:-1], True])[0]
    out = []
    for i in range(len(cut) - 1):
        s, e = cut[i], cut[i + 1]
        ga, gb = a[s:e].tolist(), b[s:e].tolist()
        nxt = {}
        for x, y in zip(ga, gb):
            nxt.setdefault(x, []).append(y)
        l_, r_ = int(lo[s]), int(hi[s])
        for x in [x for x in nxt if junc[x]]:
            while nxt.get(x):
                y = nxt[x].pop()
                ch = [x, y]
                while not junc[y] and nxt.get(y):
                    y = nxt[y].pop()
                    ch.append(y)
                out.append((l_, r_, np.array(ch, dtype=np.int64), False))
        for x in list(nxt):
            if not nxt.get(x):
                continue
            ch = [x]
            y = nxt[x].pop()
            while y != x and nxt.get(y):
                ch.append(y)
                y = nxt[y].pop()
            if y == x and len(ch) >= 3:
                out.append((l_, r_, np.array(ch, dtype=np.int64), True))
            elif len(ch) >= 2:
                out.append((l_, r_, np.array(ch + [y], dtype=np.int64), False))
    return out


def _gauss_run(U, r, g, wrap):
    k = len(U)
    if wrap:
        idx = np.arange(-r, k + r) % k
        P = U[idx]
    else:
        r2 = min(r, k - 1)
        head = 2 * U[0] - U[r2:0:-1]
        tail = 2 * U[-1] - U[-2:-r2 - 2:-1]
        P = np.concatenate([head, U, tail])
        if r2 < r:
            g = g[r - r2:len(g) - (r - r2)]
            g = g / g.sum()
    return np.stack([np.convolve(P[:, a], g, mode="valid") for a in range(3)], 1)


def _fair_run(P, wrap, h, sigma):
    k = len(P)
    if k < 3:
        return P.copy()
    Q = np.vstack([P, P[:1]]) if wrap else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = float(cum[-1])
    if total <= 0:
        return P.copy()
    sg = min(sigma * h, total / (16.0 if wrap else 8.0))
    ds = min(h, sg, total / k * 2.0) / 2.0
    ns = max(int(np.ceil(total / ds)), 4)
    x = np.linspace(0.0, total, ns, endpoint=not wrap)
    U = np.stack([np.interp(x, cum, Q[:, a]) for a in range(3)], 1)
    step = total / (ns if wrap else ns - 1)
    r = max(int(np.ceil(3.0 * sg / step)), 1)
    if wrap:
        r = min(r, ns - 1)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) * step / sg) ** 2)
    g /= g.sum()
    G1 = _gauss_run(U, r, g, wrap)
    Y = 2.0 * G1 - _gauss_run(G1, r, g, wrap)
    if wrap:
        Y, x = np.vstack([Y, Y[:1]]), np.r_[x, total]
    return np.stack([np.interp(cum[:k], x, Y[:, a]) for a in range(3)], 1)


def fair_line(X, closed, sigma=FAIR_SIGMA, corner=FAIR_CORNER, reach=FAIR_REACH, h_min=0.0):
    m = len(X)
    if m < (4 if closed else 3):
        return X.copy()
    i = np.arange(m)
    p, q = (i - 1) % m, (i + 1) % m
    lp, lq = np.linalg.norm(X[p] - X, axis=1), np.linalg.norm(X[q] - X, axis=1)
    h = float(lq.sum() / m if closed else lq[:-1].sum() / (m - 1))
    if h <= 0:
        return X.copy()
    bend = np.linalg.norm(0.5 * (X[p] + X[q]) - X, axis=1)
    fixed = (bend > corner * 0.5 * (lp + lq)) & (bend[p] < 0.35 * bend) & (bend[q] < 0.35 * bend) \
        & (np.minimum(lp, lq) > 0.75 * h)
    if not closed:
        fixed[0] = fixed[-1] = True
    Y = X.copy()
    at = np.nonzero(fixed)[0]
    h = max(h, h_min)
    if not len(at):
        Y = _fair_run(X, True, h, sigma)
    else:
        if closed:
            order = np.r_[np.arange(at[0], m), np.arange(0, at[0] + 1)]
            stops = np.r_[at - at[0], m]
        else:
            order, stops = i, at
        Z = X[order]
        for a, b in zip(stops[:-1], stops[1:]):
            if b - a >= 2:
                Z[a:b + 1] = _fair_run(Z[a:b + 1], False, h, sigma)
        Y[order] = Z
    d = Y - X
    dl = np.linalg.norm(d, axis=1)
    return X + d * np.minimum(1.0, reach * h / np.maximum(dl, 1e-30))[:, None]


def cut_fair_lines(V, T, L, pairs, ev, rings=FAIR_RINGS, snap=FAIR_SNAP):
    same = np.arange(len(T), dtype=np.int64)
    chains = seam_chains(T, L, pairs, ev)
    if not chains:
        return V, T, L, same, 0
    n = len(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-300)[:, None]
    cross = L[pairs[:, 0]] != L[pairs[:, 1]]
    pc, ec = pairs[cross], ev[cross]
    Ta = T[pc[:, 0]]
    fwd = ((Ta == ec[:, :1]) & (np.roll(Ta, -1, axis=1) == ec[:, 1:])).any(1)
    ckey = ec[:, 0] * np.int64(n) + ec[:, 1]
    ko = np.argsort(ckey)
    H = float(np.linalg.norm(V[ev[:, 0]] - V[ev[:, 1]], axis=1).mean())
    S, C, meta, sa, sb = [], [], [], [], []
    off = soff = 0
    for lf, rt, c, closed in chains:
        m = len(c)
        S.append(fair_line(V[c], closed, h_min=H))
        C.append(c)
        meta.append((off, m, closed, lf, rt, soff))
        j = np.arange(m if closed else m - 1)
        sa.append(off + j)
        sb.append(off + (j + 1) % m)
        off += m
        soff += len(j)
    S, C = np.concatenate(S), np.concatenate(C)
    sa, sb = np.concatenate(sa), np.concatenate(sb)
    meta = np.array(meta, dtype=np.int64)
    a_, b_ = C[sa], C[sb]
    e = ko[np.searchsorted(ckey[ko], np.minimum(a_, b_) * np.int64(n) + np.maximum(a_, b_))]
    left_first = fwd[e] == (a_ < b_)
    fl = np.where(left_first, pc[e, 0], pc[e, 1])
    fr = np.where(left_first, pc[e, 1], pc[e, 0])
    t = V[b_] - V[a_]
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-300)[:, None]
    gl, gr = np.zeros((len(C), 3)), np.zeros((len(C), 3))
    for x in (sa, sb):
        np.add.at(gl, x, np.cross(fn[fl], t))
        np.add.at(gr, x, np.cross(t, fn[fr]))
    gl /= np.maximum(np.linalg.norm(gl, axis=1), 1e-300)[:, None]
    gr /= np.maximum(np.linalg.norm(gr, axis=1), 1e-300)[:, None]
    d = S - V[C]
    delta = np.maximum((d * gl).sum(1), 0.0) - np.maximum((d * gr).sum(1), 0.0)
    tau = np.zeros((len(C), 3))
    for x in (sa, sb):
        np.add.at(tau, x, t)
    tau /= np.maximum(np.linalg.norm(tau, axis=1), 1e-300)[:, None]
    Sp = V[C] + np.where((delta > 0)[:, None], gl, gr) * np.abs(delta)[:, None] \
        + tau * (d * tau).sum(1)[:, None]
    Sp[delta == 0] = V[C][delta == 0]
    RS, RD, RF, rmeta, at_c = [], [], [], [], []
    ro = rs = 0
    for off_, m, closed, _, _, soff_ in meta.tolist():
        X = V[C[off_:off_ + m]]
        P, dl_ = Sp[off_:off_ + m], delta[off_:off_ + m]
        if closed:
            X, P, dl_ = np.vstack([X, X[:1]]), np.vstack([P, P[:1]]), np.r_[dl_, dl_[:1]]
        seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        total = float(cum[-1])
        nr = max(int(np.ceil(total / max(total / len(seg), 0.5 * H, 1e-300))), 1)
        u = np.linspace(0.0, total, nr + 1)
        RS.append(np.stack([np.interp(u, cum, P[:, a]) for a in range(3)], 1))
        RD.append(np.interp(u, cum, dl_))
        RF.append(soff_ + np.clip(np.searchsorted(cum, 0.5 * (u[:-1] + u[1:]), side="right") - 1,
                                  0, len(seg) - 1))
        at_c.append(np.minimum(np.rint(cum[:m] / max(total, 1e-300) * nr).astype(np.int64), nr))
        rmeta.append((ro, nr, rs))
        ro += nr + 1
        rs += nr
    RS, RD, RF, at_c = np.concatenate(RS), np.concatenate(RD), np.concatenate(RF), np.concatenate(at_c)
    rmeta = np.array(rmeta, dtype=np.int64)
    inb = np.zeros(len(T), dtype=bool)
    inb[pairs[cross].ravel()] = True
    for _ in range(rings):
        m = inb[pairs[:, 0]] | inb[pairs[:, 1]]
        inb[pairs[m].ravel()] = True
    bf = np.nonzero(inb)[0]
    bv, inv = np.unique(T[bf], return_inverse=True)
    Tl = inv.reshape(-1, 3)
    nb = len(bv)
    Lb = L[bf]
    x = np.concatenate([Tl.ravel(), Tl[:, [1, 2, 0]].ravel()])
    y = np.concatenate([Tl[:, [1, 2, 0]].ravel(), Tl.ravel()])
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o]
    starts = np.searchsorted(xs, np.arange(nb + 1))
    chain_of = np.full(nb, -1, dtype=np.int64)
    at_of = np.zeros(nb, dtype=np.int64)
    cl = np.searchsorted(bv, C)
    ck = np.repeat(np.arange(len(meta)), meta[:, 1])
    chain_of[cl] = ck
    at_of[cl] = at_c
    F = np.unique(cl)
    for _ in range(rings + 1):
        cnt = starts[F + 1] - starts[F]
        tot = int(cnt.sum())
        if not tot:
            break
        pos = np.repeat(starts[F], cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        dst, src = ys[pos], np.repeat(F, cnt)
        new = chain_of[dst] < 0
        dst, src = dst[new], src[new]
        dst, first = np.unique(dst, return_index=True)
        if not len(dst):
            break
        chain_of[dst] = chain_of[src[first]]
        at_of[dst] = at_of[src[first]]
        F = dst
    rim = np.zeros(n, dtype=bool)
    rim[T[~inb].ravel()] = True
    chain_of[rim[bv]] = -1
    vlab = np.full(nb, -1, dtype=np.int64)
    vlab[Tl.ravel()] = np.repeat(Lb, 3)
    on_line = np.zeros(nb, dtype=bool)
    on_line[cl] = True
    lf_of = np.where(chain_of >= 0, meta[np.maximum(chain_of, 0), 3], -1)
    rt_of = np.where(chain_of >= 0, meta[np.maximum(chain_of, 0), 4], -2)
    sgn0 = np.where(on_line, 0, np.where(vlab == lf_of, 1, np.where(vlab == rt_of, -1, 2)))
    chain_of[sgn0 == 2] = -1
    has = np.nonzero(chain_of >= 0)[0]
    W = V[bv[has]]
    k_ = chain_of[has]
    closed0 = meta[k_, 2].astype(bool)
    ro0, nr0, rs0 = rmeta[k_, 0], rmeta[k_, 1], rmeta[k_, 2]
    s_old = sgn0[has]
    best = np.full(len(has), np.inf)
    phi = np.zeros(len(has))
    foot = W.copy()
    for dd in range(-FAIR_WINDOW, FAIR_WINDOW):
        j = at_of[has] + dd
        j0 = np.where(closed0, j % nr0, j)
        ok = closed0 | ((j0 >= 0) & (j0 <= nr0 - 1))
        j0 = np.clip(j0, 0, nr0 - 1)
        P0, P1 = RS[ro0 + j0], RS[ro0 + j0 + 1]
        t = P1 - P0
        tt = np.clip(((W - P0) * t).sum(1) / np.maximum((t * t).sum(1), 1e-300), 0.0, 1.0)
        r = W - (P0 + t * tt[:, None])
        d2 = (r * r).sum(1)
        take = ok & (d2 < best)
        if not take.any():
            continue
        d0, d1 = RD[ro0 + j0], RD[ro0 + j0 + 1]
        seg = RF[rs0 + j0]
        wall = np.where((s_old > 0)[:, None], fn[fl[seg]],
                        np.where((s_old < 0)[:, None], fn[fr[seg]], fn[fl[seg]] + fn[fr[seg]]))
        flat_side = np.sign((np.cross(t, W - P0) * wall).sum(1))
        in_left, in_right = (d0 >= 0) & (d1 >= 0), (d0 <= 0) & (d1 <= 0)
        sg_ = np.where(s_old > 0, np.where(in_right, 1, flat_side),
                       np.where(s_old < 0, np.where(in_left, -1, flat_side),
                                np.where(in_left & in_right, 0,
                                         np.where(in_left, -1, np.where(in_right, 1, flat_side)))))
        dist = np.sqrt(d2)
        sg_ = np.where((s_old != 0) & (dist > 1.2 * np.maximum(np.abs(d0), np.abs(d1))), s_old, sg_)
        best[take] = d2[take]
        phi[take] = (sg_ * dist)[take]
        foot[take] = (W - r)[take]
    el = np.linalg.norm(V[bv[xs]] - V[bv[ys]], axis=1)
    ref = np.full(nb, np.inf)
    np.minimum.at(ref, xs, el)
    ph = np.zeros(nb)
    near = np.isfinite(best) & (np.abs(phi) < snap * ref[has])
    ph[has] = np.where(np.isfinite(best) & ~near, phi, 0.0)
    V = V.copy()
    V[bv[has[near]]] = foot[near]
    sg = np.sign(ph).astype(np.int64)
    lf_of = np.where(chain_of >= 0, meta[np.maximum(chain_of, 0), 3], -1)
    rt_of = np.where(chain_of >= 0, meta[np.maximum(chain_of, 0), 4], -2)
    side_lab = np.where(sg > 0, lf_of, rt_of)
    ea, eb = Tl, Tl[:, [1, 2, 0]]
    ekey = np.minimum(ea, eb).astype(np.int64) * nb + np.maximum(ea, eb)
    uk, eid = np.unique(ekey.ravel(), return_inverse=True)
    eid = eid.reshape(-1, 3)
    eu, ew = uk // nb, uk % nb
    can = (chain_of[eu] >= 0) & (chain_of[eu] == chain_of[ew]) & (sg[eu] * sg[ew] < 0)
    f_ok = (Lb[:, None] == lf_of[ea]) | (Lb[:, None] == rt_of[ea])
    can &= np.bincount(eid.ravel(), weights=(~f_ok).ravel(), minlength=len(uk)) == 0
    n_cut = int(can.sum())
    newv = np.full(len(uk), -1, dtype=np.int64)
    newv[can] = n + np.arange(n_cut)
    tcut = ph[eu[can]] / (ph[eu[can]] - ph[ew[can]])
    Pn = V[bv[eu[can]]] + (V[bv[ew[can]]] - V[bv[eu[can]]]) * tcut[:, None]
    V2 = np.concatenate([V, Pn]) if n_cut else V
    cm = can[eid]
    nc = cm.sum(1)
    G = bv[Tl]
    c3 = chain_of[Tl]
    one = (c3[:, 0] >= 0) & (c3[:, 0] == c3[:, 1]) & (c3[:, 1] == c3[:, 2])
    one &= (Lb == lf_of[Tl[:, 0]]) | (Lb == rt_of[Tl[:, 0]])
    s3 = sg[Tl]
    Lw = Lb.copy()
    m = one & (nc == 0) & (s3 >= 0).all(1) & (s3 > 0).any(1)
    Lw[m] = lf_of[Tl[m, 0]]
    m = one & (nc == 0) & (s3 <= 0).all(1) & (s3 < 0).any(1)
    Lw[m] = rt_of[Tl[m, 0]]
    keep0 = nc == 0
    outT, outL, outP = [G[keep0]], [Lw[keep0]], [bf[keep0]]
    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        m = (nc == 1) & cm[:, k]
        if m.any():
            a, b, c = G[m, k], G[m, k1], G[m, k2]
            mid = newv[eid[m, k]]
            outT += [np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)]
            outL += [np.where(Lb[m] >= 0, side_lab[Tl[m, k]], 0), side_lab[Tl[m, k1]]]
            outP += [bf[m], bf[m]]
        m = (nc == 2) & cm[:, k] & cm[:, k2]
        if m.any():
            a, b, c = G[m, k], G[m, k1], G[m, k2]
            m0_, m2_ = newv[eid[m, k]], newv[eid[m, k2]]
            short = (np.linalg.norm(V2[m0_] - V2[c], axis=1) <= np.linalg.norm(V2[b] - V2[m2_], axis=1))
            q1 = np.where(short[:, None], np.stack([m0_, b, c], 1), np.stack([m0_, b, m2_], 1))
            q2 = np.where(short[:, None], np.stack([m0_, c, m2_], 1), np.stack([b, c, m2_], 1))
            outT += [np.stack([a, m0_, m2_], 1), q1, q2]
            outL += [side_lab[Tl[m, k]], side_lab[Tl[m, k1]], side_lab[Tl[m, k1]]]
            outP += [bf[m], bf[m], bf[m]]
    T2 = np.concatenate([T[~inb]] + outT)
    L2 = np.concatenate([L[~inb]] + outL)
    par = np.concatenate([same[~inb]] + outP)
    if n_cut:
        p2, _ = adjacency(T2, len(V2))
        L2 = clean_islands(L2, tri_area(V2, T2), p2, FAIR_SPECK)
    return V2, T2, L2, par, n_cut


def _nearest_seg(pts, A, B):
    if len(pts) * len(A) > 600_000:
        step = max(1, 600_000 // len(A))
        return np.concatenate([_nearest_seg(pts[i:i + step], A, B)
                               for i in range(0, len(pts), step)])
    ab = (B - A)[None]
    ap = pts[:, None] - A[None]
    t = np.clip((ap * ab).sum(2) / np.maximum((ab * ab).sum(2), EPS), 0, 1)
    return np.linalg.norm(ap - t[..., None] * ab, axis=2).argmin(1)


def ray_depth(V, T, origins, direction, max_t):
    o = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    d = direction / np.linalg.norm(direction)
    oc = o.mean(0)
    reach = float(np.linalg.norm(o - oc, axis=1).max())
    v0 = V[T[:, 0]]
    rel = v0 - oc
    along = rel @ d
    perp = np.linalg.norm(rel - along[:, None] * d, axis=1)
    e1 = V[T[:, 1]] - v0
    e2 = V[T[:, 2]] - v0
    size = np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))
    near = (perp < reach + size) & (along > -size) & (along < max_t + size)
    v0, e1, e2 = v0[near], e1[near], e2[near]
    res = np.full(len(o), np.inf)
    if not len(v0):
        return res
    pv = np.cross(d, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    for i in range(len(o)):
        tv = o[i] - v0
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = (e2 * qv).sum(1) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-7)
        if hit.any():
            res[i] = float(t[hit].min())
    return res


class Solid:

    DIRS = ((0.31, 0.52, 0.80), (-0.71, 0.33, -0.62), (0.45, -0.85, 0.27))

    def __init__(self, V, T):
        from mathutils.bvhtree import BVHTree
        self._tree = BVHTree
        self.bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
        self.alive = np.ones(len(T), dtype=bool)
        self.step = float(np.linalg.norm(V.max(0) - V.min(0))) * 1e-6
        self.caps = None
        self.rng = np.random.default_rng(7)

    def update(self, V, T, oid):
        self.alive[:] = False
        self.alive[oid[oid >= 0]] = True
        rows = T[oid < 0]
        self.caps = None
        if len(rows):
            uv, inv = np.unique(rows, return_inverse=True)
            self.caps = self._tree.FromPolygons(V[uv].tolist(), inv.reshape(-1, 3).tolist(),
                                                all_triangles=True)

    def _crossings(self, o, d):
        from mathutils import Vector
        n = 0
        dv = Vector(d)
        for tree, alive in ((self.bvh, self.alive), (self.caps, None)):
            if tree is None:
                continue
            q = Vector(o)
            for _ in range(400):
                loc, _n, idx, _d = tree.ray_cast(q, dv)
                if loc is None:
                    break
                if alive is None or alive[idx]:
                    n += 1
                q = loc + dv * self.step
        return n

    def inside(self, pts):
        out = np.zeros(len(pts), dtype=bool)
        for i, pnt in enumerate(pts):
            v = 0
            for k, d in enumerate(self.DIRS):
                v += self._crossings(pnt, d) & 1
                if k == 1 and v != 1:
                    break
            out[i] = v >= 2
        return out

    def share_inside(self, V, tris, n=240):
        if not len(tris):
            return 1.0
        a = tri_area(V, tris)
        tot = float(a.sum())
        if not tot > 0:
            return 0.0
        k = min(n, int((a > 0).sum()))
        pick = self.rng.choice(len(tris), size=k, replace=False, p=a / tot)
        P = V[tris[pick]]
        w = self.rng.dirichlet((1.0, 1.0, 1.0), size=k)
        pts = (P * w[:, :, None]).sum(1)
        return float(self.inside(pts).mean())


def plate_cap(store, solid, T, L, p, depth, straight=False, need=0.97):
    V = store.array()
    Tp = T[L == p]
    if len(Tp) < 4:
        return "too few faces"
    uv = np.unique(Tp)
    mark = np.zeros(len(V), dtype=bool)
    mark[uv] = True
    Tn = T[mark[T].any(1)]
    nv, ninv = np.unique(Tn, return_inverse=True)
    loc = ninv.reshape(-1, 3)
    fn = np.cross(V[Tn[:, 1]] - V[Tn[:, 0]], V[Tn[:, 2]] - V[Tn[:, 0]])

    def gather(vals, at):
        return np.stack([np.bincount(at, weights=vals[:, j], minlength=len(nv))
                         for j in range(3)], 1)

    def unit(X):
        return X / np.maximum(np.linalg.norm(X, axis=1), 1e-30)[:, None]

    N = unit(gather(fn, loc[:, 0]) + gather(fn, loc[:, 1]) + gather(fn, loc[:, 2]))
    for _ in range(3):
        S_ = N.copy()
        for i, j in ((0, 1), (1, 2), (2, 0)):
            S_ += gather(N[loc[:, j]], loc[:, i]) + gather(N[loc[:, i]], loc[:, j])
        N = unit(S_)
    Nu = N[np.searchsorted(nv, uv)]
    Tl = np.searchsorted(uv, Tp)
    n0 = np.cross(V[Tp[:, 1]] - V[Tp[:, 0]], V[Tp[:, 2]] - V[Tp[:, 0]])
    a0 = np.linalg.norm(n0, axis=1)
    dv = np.full(len(uv), float(depth))
    if straight:
        lift = n0.sum(0)
        Nu = np.tile(lift / max(np.linalg.norm(lift), 1e-30), (len(uv), 1))
    for _ in range(0 if straight else 6):
        P = V[uv] - dv[:, None] * Nu
        n1 = np.cross(P[Tl[:, 1]] - P[Tl[:, 0]], P[Tl[:, 2]] - P[Tl[:, 0]])
        bad = (n0 * n1).sum(1) <= 0.2 * a0 * np.linalg.norm(n1, axis=1)
        if not bad.any():
            break
        hit = np.zeros(len(uv), dtype=bool)
        hit[Tl[bad].ravel()] = True
        for _k in range(2):
            grow = hit.copy()
            f = hit[Tl].any(1)
            grow[Tl[f].ravel()] = True
            hit = grow
        dv[hit] *= 0.6
    if dv.min() < 0.2 * depth:
        return "bends too sharply"
    ids = store.add(V[uv] - dv[:, None] * Nu)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[uv] = ids
    floor = remap[Tp]
    a, b = Tp.ravel(), Tp[:, [1, 2, 0]].ravel()
    _, inv, cnt = np.unique(_ekey(a, b), return_inverse=True, return_counts=True)
    bd = cnt[inv] == 1
    ea, eb = a[bd], b[bd]
    if not len(ea):
        return "no border"
    wall = np.concatenate([np.stack([ea, remap[ea], remap[eb]], 1),
                           np.stack([ea, remap[eb], eb], 1)])
    sheet = np.concatenate([wall, floor[:, ::-1]])
    V = store.array()
    n1 = np.cross(V[floor[:, 1]] - V[floor[:, 0]], V[floor[:, 2]] - V[floor[:, 0]])
    turned = float(a0[(n0 * n1).sum(1) <= 0].sum() / max(a0.sum(), 1e-30))
    if turned > 0.03:
        return "folds %.2f" % turned
    if signed_volume(V, np.concatenate([Tp, sheet])) <= 0:
        return "no volume"
    ins = solid.share_inside(V, sheet)
    if ins < need:
        return "inside %.2f" % ins
    up = n0.sum(0)
    up /= max(np.linalg.norm(up), 1e-30)
    el, et = across_tris(T, L, p, ea, eb)
    take = cap_receivers(V, T, ea, eb, el, et, up)
    if not take.any():
        return "nobody under it"
    fr = sheet[:, ::-1]
    A, B = V[ea], V[eb]
    lab_r = el[take][_nearest_seg(V[fr].mean(1), A[take], B[take])]
    lab_r = connect_shares(fr, lab_r, ea[take], eb[take], el[take])
    return dict(sheet=sheet, fr=fr, lab_r=lab_r, normal=-up, center=V[uv].mean(0), inside=ins,
                others=sorted(set(el[take].tolist())),
                touches=sorted(set(el[el >= 0].tolist())))


DEFAULTS = dict(
    flat=False,
    max_dev=0.3,
    clear=True,
    seams=True,
    smooth=3,
    min_island=0.003,
    connector="PEG",
    ball_snap=0.05,
    ball_min_r=1.25,
    peg_on="small",
    magnet_r=3.0,
    magnet_h=2.0,
    peg_fill=0.45,
    peg_min_r=0.8,
    peg_max_r=6.0,
    peg_len=1.6,
    clearance=0.15,
    wall=1.0,
    segs=32,
    plate=0.0,
    fit_gap=0.0,
    relief=0.0,
    crumb=0.02,
    split_bodies=True,
)


def _group_loops(V, loops):
    planes = [loop_plane(V, lp) for lp in loops]
    order = np.argsort([-pl[2] for pl in planes])
    used = np.zeros(len(loops), dtype=bool)
    groups = []
    for i in order:
        if used[i]:
            continue
        used[i] = True
        c, n, R, dev, rmax = planes[i]
        e1, e2 = _frame(n)
        out2 = np.stack([(V[loops[i]] - c) @ e1, (V[loops[i]] - c) @ e2], 1)
        grp = [int(i)]
        for j in order:
            if used[j]:
                continue
            Pj = V[loops[j]]
            if np.abs((Pj - c) @ n).max() > max(dev, 0.02 * R) * 1.5 + 1e-9:
                continue
            j2 = np.stack([(Pj - c) @ e1, (Pj - c) @ e2], 1)
            if _inside(j2, out2).all():
                used[j] = True
                grp.append(int(j))
        groups.append(grp)
    return groups, planes


def _poly_area(V, loops, n):
    tot = 0.0
    for i, lp in enumerate(loops):
        P = V[lp]
        a = abs(float(np.cross(P, np.roll(P, -1, 0)).sum(0) @ n)) * 0.5
        tot += a if i == 0 else -a
    return max(tot, 0.0)


FIT_FLAT = 0.97
FIT_SHARP = 0.866
FIT_FAR = 6.0


def _vert_sum(idx, vals, n):
    return np.stack([np.bincount(idx, weights=vals[:, a], minlength=n)
                     for a in range(vals.shape[1])], 1)


FIT_LOG = []


def _quads(p, q, q2, p2):
    both = (p != p2) & (q != q2)
    op = (p != p2) & (q == q2)
    oq = (p == p2) & (q != q2)
    return np.concatenate([
        np.stack([p[both], q[both], q2[both]], 1),
        np.stack([p[both], q2[both], p2[both]], 1),
        np.stack([p[op], q[op], p2[op]], 1),
        np.stack([p[oq], q[oq], q2[oq]], 1)])


def _fit_piece(V, T, cap, plug, s, relief):
    nv = len(V)
    fnv = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    a2 = np.linalg.norm(fnv, axis=1)
    fn = fnv / np.maximum(a2, 1e-300)[:, None]
    face = cap & ~plug
    surf = ~cap
    on_face = np.zeros(nv, dtype=bool)
    on_face[T[face]] = True
    on_surf = np.zeros(nv, dtype=bool)
    on_surf[T[surf]] = True
    Tf, nf, wf = T[face], fn[face], a2[face]
    idx = Tf.ravel()
    n3 = np.repeat(nf, 3, axis=0)
    w3 = np.repeat(wf, 3)
    A = np.zeros((nv, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            A[:, i, j] = A[:, j, i] = np.bincount(idx, weights=w3 * n3[:, i] * n3[:, j], minlength=nv)
    b = _vert_sum(idx, n3 * w3[:, None], nv)
    fv = np.nonzero(on_face)[0]
    Af = A[fv]
    tr = np.trace(Af, axis1=1, axis2=2)
    ok = tr > 0
    Af = Af + (1e-4 * np.where(ok, tr, 1.0))[:, None, None] * np.eye(3)
    u = np.zeros((nv, 3))
    u[fv] = -np.linalg.solve(Af, b[fv][..., None])[..., 0]
    u[fv[~ok]] = 0.0
    ul = np.linalg.norm(u, axis=1)
    u *= np.minimum(1.0, 2.5 / np.maximum(ul, 1e-30))[:, None]
    ul = np.minimum(ul, 2.5)
    uh = u / np.maximum(ul, 1e-30)[:, None]
    rimm = on_face & on_surf
    rim = np.nonzero(rimm)[0]
    capi = np.nonzero(cap)[0]
    out = dict(V=V, T=T, keep=np.ones(len(T), dtype=bool), added=0,
               skin=np.zeros(len(T), dtype=bool), flat=0, whole=True)

    d = u * s
    d[rim] = 0.0
    if plug.any():
        pi = np.nonzero(plug)[0]
        uvp, inv = np.unique(T[pi], return_inverse=True)
        loc = inv.reshape(-1, 3)
        comp_p = components(len(loc), adjacency(loc, len(uvp))[0])
        k = int(comp_p.max()) + 1
        vc = np.zeros(len(uvp), dtype=np.int64)
        vc[loc.ravel()] = np.repeat(comp_p, 3)
        root = on_face[uvp]
        cnt = np.bincount(vc[root], minlength=k)
        mean = _vert_sum(vc[root], (u * s)[uvp[root]], k) / np.maximum(cnt, 1)[:, None]
        own = ~root
        d[uvp[own]] = mean[vc[own]]
    if not len(rim):
        out["V"] = V + d
        return out

    pairs, ev = adjacency(T, nv)
    f0, f1 = pairs[:, 0], pairs[:, 1]
    re = (cap[f0] & surf[f1]) | (cap[f1] & surf[f0])
    rf = np.where(cap[f0[re]], f0[re], f1[re])
    rv = ev[re]
    deg = np.bincount(rv.ravel(), minlength=nv)
    Tr = T[rf]
    hit = ((Tr == rv[:, :1]) & (Tr[:, [1, 2, 0]] == rv[:, 1:])).any(1)
    ra = np.where(hit, rv[:, 0], rv[:, 1])
    rb = np.where(hit, rv[:, 1], rv[:, 0])
    dup = rimm & (deg == 2)

    cham = np.zeros(nv, dtype=bool)
    if relief > 0:
        same = face[f0] & face[f1] & ((fn[f0] * fn[f1]).sum(1) > FIT_SHARP)
        comp = components(len(T), pairs[same])
        k = int(comp.max()) + 1
        ca = np.bincount(comp[face], weights=a2[face], minlength=k)
        cvec = _vert_sum(comp[face], fnv[face], k)
        flat = (np.linalg.norm(cvec, axis=1) > FIT_FLAT * np.maximum(ca, 1e-300)) \
            & (0.5 * ca > 30.0 * relief * relief)
        cid = np.where(face & flat[comp], comp, -1)
        lo = np.full(nv, np.iinfo(np.int64).max)
        hi = np.full(nv, -2, dtype=np.int64)
        cc = np.repeat(cid[capi], 3)
        np.minimum.at(lo, T[capi].ravel(), cc)
        np.maximum.at(hi, T[capi].ravel(), cc)
        cham = dup & (lo == hi) & (lo >= 0)
        on = cham[ra] | cham[rb]
        out["flat"] = int(len(np.unique(cid[rf[on]])))

    Ts = T[surf]
    ns = _vert_sum(Ts.ravel(), np.repeat(fnv[surf], 3, axis=0), nv)
    ns /= np.maximum(np.linalg.norm(ns, axis=1), 1e-300)[:, None]
    h_rim = float(np.median(np.linalg.norm(V[rb] - V[ra], axis=1))) if len(ra) else 1.0
    n_even = int(np.clip(2.0 * (2.0 * (s + (relief if cham.any() else 0.0)) / max(h_rim, 1e-30)) ** 2, 2, 200))

    def even(X, n):
        for _ in range(n):
            nb = _vert_sum(np.r_[ra, rb], np.vstack([X[rb], X[ra]]), nv)
            X[dup] = 0.5 * X[dup] + 0.25 * nb[dup]
        return X

    ur = even(u.copy(), n_even)
    ul[rim] = np.linalg.norm(ur[rim], axis=1)
    uh[rim] = ur[rim] / np.maximum(ul[rim], 1e-30)[:, None]
    ns = even(ns, n_even)
    ns /= np.maximum(np.linalg.norm(ns, axis=1), 1e-300)[:, None]
    need = np.zeros(nv)
    need[rim] = s * ul[rim]
    need[cham] += relief
    back = uh[rim]
    g = back - (back * ns[rim]).sum(1)[:, None] * ns[rim]
    gl = np.linalg.norm(g, axis=1)
    gg = gl * gl
    far = np.where(gl > 1e-3, np.minimum(1.0 / np.maximum(gg, 1e-300), FIT_FAR / np.maximum(gl, 1e-300)), 0.0)
    vec = np.zeros((nv, 3))
    vec[rim] = g * (far * need[rim])[:, None]
    vec[~dup] = 0.0
    vec = even(vec, max(2, n_even // 4))

    d1 = np.nonzero(dup)[0]
    d2 = np.nonzero(cham)[0]
    id1 = np.arange(nv, dtype=np.int64)
    id1[d1] = nv + np.arange(len(d1))
    id2 = id1.copy()
    id2[d2] = nv + len(d1) + np.arange(len(d2))
    T2 = T.copy()
    T2[capi] = id2[T[capi]]
    flap = _quads(ra, rb, id1[rb], id1[ra])
    slope = _quads(id1[ra], id1[rb], id2[rb], id2[ra])
    Vn = np.vstack([V + d, V[d1], np.zeros((len(d2), 3))])
    w = np.full(len(d2), float(relief))
    base = step = np.zeros((0, 3))
    if len(d2):
        e = V[rb] - V[ra]
        inw = np.cross(fn[rf], e)
        inw /= np.maximum(np.linalg.norm(inw, axis=1), 1e-300)[:, None]
        tsum = _vert_sum(np.r_[ra, rb], np.vstack([inw, inw]), nv)
        tn = np.linalg.norm(tsum, axis=1)
        tdir = tsum / np.maximum(tn, 1e-300)[:, None]
        miter = 1.0 / np.maximum(tn / np.maximum(deg, 1), 0.5)
        base = V[d2] + ur[d2] * s
        step = even(tdir * miter[:, None], max(2, n_even // 4))[d2]
    k = np.ones(len(d1))
    chk = capi[dup[T[capi]].any(1)]
    tk = V[T[chk]]
    longest = np.sqrt(np.maximum.reduce([((tk[:, a_] - tk[:, b_]) ** 2).sum(1) for a_, b_ in ((0, 1), (1, 2), (2, 0))]))
    chk = chk[a2[chk] > 0.5 * s * longest]
    slot1 = np.full(nv, -1, dtype=np.int64)
    slot1[d1] = np.arange(len(d1))
    slot1[d2] = -1
    slot2 = np.full(nv, -1, dtype=np.int64)
    slot2[d2] = np.arange(len(d2))
    lo2 = nv + len(d1)
    for rnd in range(8):
        Vn[nv:lo2] = V[d1] + vec[d1] * k[:, None]
        Vn[lo2:] = base + step * w[:, None]
        tc = T2[chk]
        nn = np.cross(Vn[tc[:, 1]] - Vn[tc[:, 0]], Vn[tc[:, 2]] - Vn[tc[:, 0]])
        bad = (nn * fn[chk]).sum(1) < 0.25 * a2[chk]
        if not bad.any():
            break
        tv = T[chk[bad]].ravel()
        h1 = slot1[tv]
        h1 = np.unique(h1[h1 >= 0])
        h2 = slot2[tv]
        h2 = np.unique(h2[h2 >= 0])
        k[h1] *= 0.5 if rnd < 6 else 0.0
        w[h2] *= 0.5 if rnd < 6 else 0.0
    Vn[nv:lo2] = V[d1] + vec[d1] * k[:, None]
    Vn[lo2:] = base + step * w[:, None]
    slid = V.copy()
    slid[d1] = Vn[nv:lo2]
    Tall = np.concatenate([T2, flap, slope])
    n_flap = len(flap)
    out.update(V=Vn, T=Tall, added=len(flap) + len(slope))

    src = np.full(nv, -1, dtype=np.int64)
    src[rim] = rim
    front = rimm.copy()
    ea = np.concatenate([Ts[:, 0], Ts[:, 1], Ts[:, 2], Ts[:, 1], Ts[:, 2], Ts[:, 0]])
    eb = np.concatenate([Ts[:, 1], Ts[:, 2], Ts[:, 0], Ts[:, 0], Ts[:, 1], Ts[:, 2]])
    for _ in range(60):
        m = front[ea] & (src[eb] < 0)
        if not m.any():
            break
        cb, cs = eb[m], src[ea[m]]
        h = ((V[cb] - V[cs]) * uh[cs]).sum(1)
        ok = h < need[cs]
        cb, cs, h = cb[ok], cs[ok], h[ok]
        if not len(cb):
            break
        o = np.argsort(h - need[cs], kind="stable")
        cb, cs = cb[o], cs[o]
        ub, first = np.unique(cb, return_index=True)
        src[ub] = cs[first]
        front = np.zeros(nv, dtype=bool)
        front[ub] = True

    rows = np.r_[np.nonzero(surf)[0], len(T) + np.arange(n_flap)]
    n_all = len(Vn)
    fn_rows = np.vstack([fn[surf], np.zeros((n_flap, 3))])
    a2_rows = np.r_[a2[surf], np.full(n_flap, np.inf)]
    joined = src.copy()
    for rnd in range(5):
        to = np.arange(n_all, dtype=np.int64)
        mv = joined >= 0
        to[:nv][mv] = id1[joined[mv]]
        Tn = Tall.copy()
        Tn[rows] = to[Tall[rows]]
        gone = np.zeros(len(Tall), dtype=bool)
        gone[rows] = (Tn[rows, 0] == Tn[rows, 1]) | (Tn[rows, 1] == Tn[rows, 2]) | (Tn[rows, 0] == Tn[rows, 2])
        live = ~gone[rows]
        tl = Tn[rows[live]]
        nn = np.cross(Vn[tl[:, 1]] - Vn[tl[:, 0]], Vn[tl[:, 2]] - Vn[tl[:, 0]])
        bad = ((nn * fn_rows[live]).sum(1) <= 0) & (np.linalg.norm(nn, axis=1) > 0.25 * a2_rows[live])
        if not bad.any() or rnd == 4:
            break
        tb = Tall[rows[live][bad]]
        tb = tb[(tb < nv).all(1)]
        sb = joined[tb]
        best = sb.max(1)
        free = (sb < 0) & (best >= 0)[:, None]
        if not free.any():
            break
        joined[tb[free]] = np.repeat(best, 3).reshape(-1, 3)[free]
    li = np.nonzero(~gone)[0]
    ts = np.sort(Tn[li], axis=1)
    key = (ts[:, 0] * n_all + ts[:, 1]) * n_all + ts[:, 2]
    o = np.argsort(key, kind="stable")
    ks = key[o]
    twin = np.zeros(len(li), dtype=bool)
    eq = ks[1:] == ks[:-1]
    grp = np.r_[0, np.cumsum(~eq)]
    size = np.bincount(grp)
    twin[o] = size[grp] == 2
    gone[li[twin]] = True
    n_bad = _open_edges(Tn[~gone], n_all)
    FIT_LOG.append(dict(held=round(float((k < 0.99).mean()), 3) if len(k) else 0.0,
                        gg=np.round(np.percentile(gg, [5, 25, 50, 75, 95]), 2).tolist(),
                        ul=np.round(np.percentile(ul[rim], [5, 50, 95]), 2).tolist(),
                        slide=np.round(np.percentile(np.linalg.norm(slid[rim] - V[rim], axis=1), [5, 50, 95]), 3).tolist(),
                        tris=len(T), rim=int(len(rim)), strip=int((src >= 0).sum() - len(rim)),
                        gone=int(gone.sum()), bad_edges=n_bad, turned=int(bad.sum()), rounds=rnd))
    if not n_bad and not bad.any():
        out.update(T=Tn[~gone], keep=~gone[:len(T)], added=int((~gone[len(T):]).sum()),
                   skin=np.zeros(int((~gone).sum()), dtype=bool))
        return out
    skin = np.zeros(len(Tall), dtype=bool)
    skin[np.nonzero(surf)[0]] = (src[Ts] >= 0).all(1)
    skin[len(T):len(T) + n_flap] = True
    out.update(skin=skin, whole=False)
    return out


def fit_pieces(parts, gap=0.0, relief=0.0):
    n_gap = n_rel = n_skin = 0
    s = 0.5 * max(float(gap), 0.0)
    relief = max(float(relief), 0.0)
    if s <= 0 and relief <= 0:
        return 0, 0, 0
    del FIT_LOG[:]
    for p in parts:
        cap = p["cut"] if "cut" in p else p["orig"] < 0
        if not cap.any() or cap.all():
            continue
        plug = p.get("plug")
        if plug is None:
            plug = np.zeros(len(cap), dtype=bool)
        r = _fit_piece(p["verts"], p["tris"], cap, plug, s, relief)
        keep, added = r["keep"], r["added"]
        p["orig"] = np.r_[p["orig"][keep], np.full(added, -1, dtype=p["orig"].dtype)]
        p["plug"] = np.r_[plug[keep], np.zeros(added, dtype=bool)]
        p["cut"] = np.r_[cap[keep], np.ones(added, dtype=bool)]
        p["skin"] = r["skin"]
        uv, inv = np.unique(r["T"], return_inverse=True)
        p["verts"], p["tris"] = r["V"][uv], inv.reshape(-1, 3)
        p["volume"] = signed_volume(p["verts"], p["tris"])
        p["open_edges"] = _open_edges(p["tris"], len(uv))
        n_gap += len(p.get("caps", [])) if s > 0 else 0
        n_rel += r["flat"]
        n_skin += not r["whole"]
    return n_gap, n_rel, n_skin


def _open_edges(T, n_v):
    a = T.ravel()
    b = T[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b).astype(np.int64) * n_v + np.maximum(a, b)
    _, cnt = np.unique(key, return_counts=True)
    return int((cnt != 2).sum())


def split_mesh(V, T, L, opts=None, progress=None):
    o = dict(DEFAULTS)
    o.update(opts or {})
    say = progress or (lambda f, t: None)
    warnings = []

    say(0.02, "Preparing the mesh")
    V, T, keep = weld(np.asarray(V, dtype=np.float64), np.asarray(T, dtype=np.int64))
    L = np.asarray(L, dtype=np.int64)[keep]
    area = tri_area(V, T)
    pairs, ev = adjacency(T, len(V))
    n_open = int(3 * len(T) - 2 * len(pairs))
    L = clean_islands(L, area, pairs, o["min_island"])
    if o["smooth"]:
        L = smooth_labels(L, pairs, o["smooth"])
        L = clean_islands(L, area, pairs, o["min_island"])
    n_before = len(np.unique(L))
    checked = not n_open and not o["flat"] and o.get("check", True)
    L = merge_flat_sheets(V, T, L, pairs, ev=ev if checked else None)
    n_sheet = n_before - len(np.unique(L))
    if n_sheet:
        warnings.append("%d part%s only one flat face (no thickness) and "
                        "joined the part next to it." % (n_sheet, " was" if n_sheet == 1 else "s were"))
    n_teeth = 0
    par0 = np.arange(len(T))
    if o.get("seams", True) and not n_open:
        say(0.05, "Drawing the cut lines smoothly")
        V, T, L, par0, n_teeth = cut_fair_lines(V, T, L, pairs, ev)
        if n_teeth:
            area = tri_area(V, T)
    del pairs, ev
    oid = np.arange(len(T))
    solid = None
    checks = []
    n_plate = n_joined = n_rough = 0
    plate_depth = max(float(o["plate"]), 0.004 * float(np.linalg.norm(V.max(0) - V.min(0))))
    if checked:
        say(0.08, "Preparing the mesh")
        solid = Solid(V, T)
    if n_open:
        warnings.append("The model has %d open edges (holes). Pieces stay open "
                        "there: run Clean tab > Prep New Model first." % n_open)

    labels = np.unique(L)
    part_area = np.bincount(L, weights=area, minlength=int(L.max()) + 1)
    order = labels[np.argsort(part_area[labels])].tolist()
    store = VertStore(V)
    done, done_o = {}, {}
    cap_info = {int(l): [] for l in labels}
    pins, seams_out = [], []
    n_fan = n_sheet_caps = 0

    for step, p in enumerate(order[:-1]):
        say(0.12 + 0.76 * step / max(1, len(order) - 1),
            "Cutting part %d of %d" % (step + 1, len(order)))
        if not (L == p).any():
            continue
        V = store.array()
        L = absorb_islands(V, T, L, p)
        loops, _ = part_loops(T, L, p)
        if not loops:
            m = L == p
            done[p], done_o[p] = T[m], oid[m]
            T, L, oid = T[~m], L[~m], oid[~m]
            continue
        if o["flat"]:
            changed = False
            for lp in loops:
                V, T, L, ch, par_ = planarize(V, T, L, lp, p, o["max_dev"], o["clear"])
                if ch:
                    oid = np.where(oid[par_] >= 0, -3, oid[par_])
                changed |= ch
            if changed:
                store.reset(V)
                loops, _ = part_loops(T, L, p)
        L = remove_ears(T, L, p)
        L = absorb_islands(V, T, L, p)
        loops, _ = part_loops(T, L, p)
        if not loops or not (L == p).any():
            continue
        groups, planes = _group_loops(V, loops)
        groups.sort(key=lambda g: -planes[g[0]][2])
        if solid is not None:
            solid.update(V, T, oid)
        cap_p, cap_r, cap_rl = [], [], []
        tag_p, tag_r = [], []
        pegged = set()
        seams_new, ci_new, pins_new = [], [], []
        nf = ns = 0
        for grp in groups:
            gl = [loops[k] for k in grp]
            c, n, R, dev, rmax = planes[grp[0]]
            n_p = -n
            flat = dev <= max(1e-7, 3e-4 * R)
            ea = np.concatenate(gl)
            eb = np.concatenate([np.roll(l, -1) for l in gl])
            el, et = across_tris(T, L, p, ea, eb)
            A, B = V[ea], V[eb]
            known = el >= 0
            take = cap_receivers(V, T, ea, eb, el, et, n_p)
            plan = None
            info = dict(p=int(p), center=c, normal=n_p, radius=R, flat=bool(flat),
                        connector="NONE", others=sorted(set(el[take].tolist())),
                        touches=sorted(set(el[known].tolist())))
            if o["connector"] != "NONE" and len(gl) == 1 and known.all():
                plan, why = _plan_connector(V, T, L, gl[0], p, c, n_p,
                                            part_area, el, o, pegged, take)
                if plan is None:
                    info["skipped"] = why
                elif dev > 0.45 * R:
                    plan = None
                    info["skipped"] = "border winds too much"
            chords = surface_chords(T, gl)
            ring = (dict(center3d=plan["c3"], r=plan["r_hole"], segs=plan["segs"])
                    if plan else None)
            sheet, ring_ids, thetas, kind = build_cap(
                store, gl, n_p, ring, chords,
                None if solid is None else
                (lambda tris_: solid.share_inside(store.array(), tris_, 120)))
            info["kind"] = kind
            if kind != "cdt":
                nf += kind == "fan"
                ns += kind == "split"
                if plan is not None and ring_ids is None:
                    info["skipped"] = "border winds too much"
                    plan = None
            fp, fr = sheet, sheet[:, ::-1]
            pp = prr = sheet[:0]
            if plan is not None:
                e1, e2 = _frame(n_p)
                pp = plug_tris(store, ring_ids, thetas, plan["c3"], e1, e2, n_p,
                               plan["r_p"], plan["d_p"], plan["s_p"], plan["chamfer"],
                               plan.get("prof_p"), plan["mouth"])
                prr = plug_tris(store, ring_ids[::-1], thetas[::-1], plan["c3"], e1, e2,
                                -n_p, plan["r_r"], plan["d_r"], plan["s_r"], plan["chamfer"],
                                plan.get("prof_r"), plan["mouth"])
                info["connector"] = o["connector"]
                info["mate"] = int(plan["mate"])
                info["c3"] = np.asarray(plan["c3"], dtype=np.float64)
                info["axis"] = np.asarray(n_p, dtype=np.float64)
                info["r_hole"] = float(plan["r_hole"])
                if plan.get("ball"):
                    info["ball"] = {k: v for k, v in plan["ball"].items()
                                    if k not in ("ball", "socket")}
                info["peg_r"] = plan["r"]
                info["peg_depth"] = plan["depth"]
                info["peg_on_p"] = plan["s_p"] > 0
                pegged.add(plan["mate"])
                if plan["pin"] is not None:
                    pins_new.append(plan["pin"])
            V = store.array()
            cap_p += [fp, pp]
            tag_p += [-1, -2]
            if take.any():
                cen = V[fr].mean(1)
                lab_r = el[take][_nearest_seg(cen, A[take], B[take])]
                lab_r = connect_shares(fr, lab_r, ea[take], eb[take], el[take])
                lab_pl = np.zeros(0, dtype=np.int64)
                if plan is not None:
                    home = plan["mate"]
                    rr = plan["r_hole"] + o["wall"]
                    lab_r[((cen - plan["c3"]) ** 2).sum(1) < rr * rr] = home
                    lab_pl = np.full(len(prr), home, dtype=np.int64)
                cap_r += [fr, prr]
                tag_r += [-1, -2]
                cap_rl += [lab_r, lab_pl]
            peg_p = bool(plan and plan["s_p"] > 0)
            peg_r = bool(plan and plan["s_r"] > 0)
            a_cap = _poly_area(V, gl, n_p)
            ci_new.append((int(p), dict(center=c, normal=n_p, area=a_cap, flat=bool(flat),
                                        peg=peg_p, other=info["others"])))
            for q in info["others"]:
                ci_new.append((int(q), dict(center=c, normal=-n_p, area=a_cap,
                                            flat=bool(flat), peg=peg_r, other=[int(p)])))
            seams_new.append(info)
        m = L == p
        sheets_p = [t for t in cap_p if len(t)]
        tags_p = [g_ for t, g_ in zip(cap_p, tag_p) if len(t)]
        if solid is not None:
            Tp = T[m]
            an = np.cross(V[Tp[:, 1]] - V[Tp[:, 0]], V[Tp[:, 2]] - V[Tp[:, 0]]) * 0.5
            a_patch = float(np.linalg.norm(an, axis=1).sum())
            flatness = float(np.linalg.norm(an.sum(0)) / max(a_patch, EPS))
            up_ = an.sum(0) / max(float(np.linalg.norm(an.sum(0))), EPS)
            a_each = np.linalg.norm(an, axis=1)
            lifts = float(a_each[an @ up_ >= -0.15 * a_each].sum() / max(a_patch, EPS))
            can_plate = lifts >= 0.95 and flatness >= 0.15
            depth = min(plate_depth, 0.25 * float(np.sqrt(a_patch)))
            sh = np.concatenate(sheets_p) if sheets_p else Tp[:0]
            inside = solid.share_inside(V, sh) if len(sh) else 0.0
            vol = float(signed_volume(V, np.concatenate([Tp, sh]))) if len(sh) else 0.0
            good = inside >= 0.97 and vol > 0
            thin = vol < 0.5 * depth * a_patch
            verdict = "cut"
            if not good or thin:
                got = None
                why_not = "wraps round" if not can_plate else "too small"
                if can_plate and depth >= 0.4 * plate_depth:
                    need = 0.97 if good else max(0.9, min(0.97, inside + 0.03))
                    for dd, straight in ((depth, False), (depth, True),
                                         (0.5 * depth, False), (0.5 * depth, True)):
                        got = plate_cap(store, solid, T, L, p, dd, straight, need)
                        if not isinstance(got, str):
                            break
                        why_not, got = got, None
                V = store.array()
                if got is not None:
                    verdict = "plate"
                    sheets_p, tags_p = [got["sheet"]], [-1]
                    cap_r, cap_rl, tag_r = [got["fr"]], [got["lab_r"]], [-1]
                    pins_new, nf, ns = [], 0, 0
                    seams_new = [dict(p=int(p), center=got["center"], normal=got["normal"],
                                      radius=float(np.sqrt(a_patch / np.pi)), flat=False,
                                      connector="NONE", others=got["others"],
                                      touches=got["touches"], kind="plate", depth=float(dd))]
                    ci_new = [(int(p), dict(center=got["center"], normal=got["normal"],
                                            area=a_patch, flat=False, peg=False,
                                            other=got["others"]))]
                    ci_new += [(int(q), dict(center=got["center"], normal=-got["normal"],
                                             area=a_patch, flat=False, peg=False,
                                             other=[int(p)])) for q in got["others"]]
                elif good:
                    verdict = "cut"
                elif inside >= 0.6 and vol > 0:
                    verdict = "rough"
                else:
                    verdict = "joined"
            checks.append(dict(p=int(p), inside=inside, volume=vol, area=a_patch,
                               flatness=flatness, lifts=lifts, depth=depth, verdict=verdict,
                               plate=("" if good and not thin else "yes" if verdict == "plate"
                                      else why_not), n_tris=int(len(Tp)),
                               center=V[Tp].mean((0, 1)),
                               kinds=[s_["kind"] for s_ in seams_new]))
            if verdict == "joined":
                ea_ = np.concatenate(loops)
                eb_ = np.concatenate([np.roll(l, -1) for l in loops])
                el_ = across_labels(T, L, p, ea_, eb_)
                ok_ = el_ >= 0
                if ok_.any():
                    ln_ = np.linalg.norm(V[eb_] - V[ea_], axis=1)
                    labs_, inv_ = np.unique(el_[ok_], return_inverse=True)
                    q = int(labs_[np.argmax(np.bincount(inv_, weights=ln_[ok_]))])
                    L = L.copy()
                    L[m] = q
                    n_joined += 1
                    continue
            n_plate += verdict == "plate"
            n_rough += verdict == "rough"
        for lab_, ci_ in ci_new:
            cap_info[lab_].append(ci_)
        seams_out += seams_new
        pins += pins_new
        n_fan += nf
        n_sheet_caps += ns
        done[p] = np.concatenate([T[m]] + sheets_p)
        done_o[p] = np.concatenate([oid[m]] + [np.full(len(t), g_, dtype=np.int64)
                                               for t, g_ in zip(sheets_p, tags_p)])
        new_r = [t for t in cap_r if len(t)]
        new_g = [g_ for t, g_ in zip(cap_r, tag_r) if len(t)]
        T = np.concatenate([T[~m]] + new_r)
        L = np.concatenate([L[~m]] + [l for l in cap_rl if len(l)])
        oid = np.concatenate([oid[~m]] + [np.full(len(t), g_, dtype=np.int64)
                                          for t, g_ in zip(new_r, new_g)])

    for l in np.unique(L).tolist():
        done_o[l] = (np.concatenate([done_o[l], oid[L == l]]) if l in done else oid[L == l])
        done[l] = (np.concatenate([done[l], T[L == l]]) if l in done else T[L == l])
    if n_sheet_caps:
        warnings.append("%d cut face%s made of several faces (the border winds too "
                        "much for one flat face), no peg there."
                        % (n_sheet_caps, " is" if n_sheet_caps == 1 else "s are"))
    if n_fan:
        warnings.append("%d cut face%s closed with a simple fan (rough)."
                        % (n_fan, " was" if n_fan == 1 else "s were"))
    if n_plate:
        warnings.append("%d piece%s: a thin plate of the surface that sits "
                        "in a pocket (glue it in)." % (n_plate, " is an inlay" if n_plate == 1
                                                       else "s are inlays"))
    if n_joined:
        warnings.append("%d part%s no body of %s own (no cut face fits inside the "
                        "model there) and stayed with the part next to %s."
                        % (n_joined, " has" if n_joined == 1 else "s have",
                           "its" if n_joined == 1 else "their", "it" if n_joined == 1 else "them"))
    if n_rough:
        warnings.append("%d cut face%s rough: the pieces there meet on a hidden, wavy "
                        "face and may need sanding to fit."
                        % (n_rough, " is" if n_rough == 1 else "s are"))

    say(0.9, "Making the pieces")
    Vall = store.array()
    parts = []
    n_crumb = 0
    next_label = max(done) + 1 if done else 0
    for l in sorted(done):
        tr, tro = done[l], done_o[l]
        if not len(tr):
            continue
        uv, inv = np.unique(tr, return_inverse=True)
        loc = inv.reshape(-1, 3)
        comp = components(len(loc), adjacency(loc, len(uv))[0])
        bodies, bodies_o = [tr], [tro]
        if comp.max() > 0:
            vols = np.array([signed_volume(Vall, tr[comp == c_])
                             for c_ in range(int(comp.max()) + 1)])
            big = float(np.abs(vols).max())
            main = int(np.argmax(np.abs(vols)))
            bodies, bodies_o = [tr[comp == main]], [tro[comp == main]]
            for c_ in range(len(vols)):
                if c_ == main:
                    continue
                if vols[c_] < o["crumb"] * big:
                    n_crumb += 1
                elif o["split_bodies"]:
                    bodies.append(tr[comp == c_])
                    bodies_o.append(tro[comp == c_])
                else:
                    bodies[0] = np.concatenate([bodies[0], tr[comp == c_]])
                    bodies_o[0] = np.concatenate([bodies_o[0], tro[comp == c_]])
        for bi, tb in enumerate(bodies):
            uv, inv = np.unique(tb, return_inverse=True)
            pt = inv.reshape(-1, 3)
            pv = Vall[uv]
            lab = int(l) if bi == 0 else next_label
            next_label += bi > 0
            to = bodies_o[bi]
            parts.append(dict(label=lab, of=int(l), verts=pv, tris=pt,
                              orig=np.where(to >= 0, np.nonzero(keep)[0][par0[np.maximum(to, 0)]], -1),
                              plug=to == -2, cut=(to == -1) | (to == -2),
                              caps=cap_info.get(int(l), []) if bi == 0 else [],
                              open_edges=_open_edges(pt, len(uv)),
                              volume=signed_volume(pv, pt)))
    if n_crumb:
        warnings.append("%d thin crumb%s between pieces left out." % (n_crumb, "" if n_crumb == 1 else "s"))
    fit = (0, 0, 0)
    if (o["fit_gap"] > 0 or o["relief"] > 0) and not n_open:
        say(0.96, "Making the pieces fit")
        fit = fit_pieces(parts, o["fit_gap"], o["relief"])
    bad = [p_["label"] for p_ in parts if p_["open_edges"]]
    if bad and not n_open:
        warnings.append("%d pieces are not fully closed." % len(bad))
    say(1.0, "Done")
    return dict(parts=parts, pins=pins, seams=seams_out, warnings=warnings, checks=checks,
                teeth=n_teeth, fit=dict(gap=float(o["fit_gap"]) if fit[0] else 0.0,
                                         relief=float(o["relief"]), faces=fit[0], trimmed=fit[1],
                                         skins=fit[2]))


def _plan_connector(V, T, L, loop, p, c, n_p, part_area, el, o, pegged, take=None):
    e1, e2 = _frame(n_p)
    P = V[loop]
    l2 = np.stack([(P - c) @ e1, (P - c) @ e2], 1)
    cen2, r_in = biggest_circle([l2])
    cl = o["clearance"]
    magnet = o["connector"] == "MAGNET"
    ball = o["connector"] == "BALL"
    if ball:
        r = min(r_in * o["peg_fill"], o["peg_max_r"], r_in - cl - o["wall"])
        if r < max(o["peg_min_r"], o["ball_min_r"]):
            return None, "too small"
    elif magnet:
        r = o["magnet_r"]
        if r > r_in - 2 * cl - o["wall"]:
            return None, "too small"
    else:
        r = min(r_in * o["peg_fill"], o["peg_max_r"], r_in - 2 * cl - o["wall"])
        if r < o["peg_min_r"]:
            return None, "too small"
    c3 = c + cen2[0] * e1 + cen2[1] * e2
    A, B = V[loop], V[np.roll(loop, -1)]
    if take is None or not take.any():
        take = np.ones(len(loop), dtype=bool)
    mate = int(el[take][_nearest_seg(c3[None], A[take], B[take])[0]])
    if mate in pegged:
        return None, "second face of the same two parts"
    want = 2 * r * o["peg_len"]
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    rim = c3 + (r + cl + o["wall"]) * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    probes = np.concatenate([c3[None], rim])
    is_p = L == p

    def room(in_p):
        direction = -n_p if in_p else n_p
        Tp = T[is_p] if in_p else T[~is_p]
        t = ray_depth(V, Tp, probes + direction * 1e-6, direction,
                      want * 4 + o["wall"] * 4)
        return float(t.min())

    plan = dict(c3=c3, r=r, r_hole=r + 2 * cl, segs=int(o["segs"]),
                chamfer=0.12 * r, mate=mate, pin=None,
                mouth=min(float(o.get("relief", 0.0)), 0.9 * cl))
    if magnet:
        h = o["magnet_h"]
        if min(room(True), room(False)) - o["wall"] < h + cl:
            return None, "too thin"
        plan.update(segs=max(32, int(o["segs"])), chamfer=0.0,
                    r_p=r + cl, d_p=h + cl, s_p=-1, r_r=r + cl, d_r=h + cl, s_r=-1,
                    depth=2 * h)
        return plan, ""
    if o["connector"] == "DOWEL":
        dp = min(want * 0.5, room(True) - o["wall"])
        dq = min(want * 0.5, room(False) - o["wall"])
        if min(dp, dq) < max(0.6 * r, 0.8):
            return None, "too thin"
        plan.update(r_p=r + cl, d_p=dp + cl, s_p=-1, r_r=r + cl, d_r=dq + cl, s_r=-1,
                    depth=dp + dq)
        plan["pin"] = dict(center=c3, axis=n_p, r=r, length=dp + dq - 2 * cl,
                           below=dp - cl, segs=int(o["segs"]), e1=e1, e2=e2,
                           between=(int(p), mate))
        return plan, ""
    p_small = (part_area[p] <= part_area[mate]) == (o.get("peg_on", "small") != "big")
    if ball:
        bp = ball_profiles(r, cl, o["ball_snap"])
        plan["r_hole"] = bp["ro"] + max(2 * cl, 0.06 * r)
        plan["segs"] = max(32, int(o["segs"]))
        for ball_on_p in ((True, False) if p_small else (False, True)):
            if room(not ball_on_p) - o["wall"] < bp["top_socket"]:
                continue
            side_b = dict(r=bp["rn"], d=bp["top_ball"], s=+1, prof=bp["ball"])
            side_s = dict(r=bp["ro"], d=bp["top_socket"], s=-1, prof=bp["socket"])
            mine, other = (side_b, side_s) if ball_on_p else (side_s, side_b)
            plan.update(r_p=mine["r"], d_p=mine["d"], s_p=mine["s"], prof_p=mine["prof"],
                        r_r=other["r"], d_r=other["d"], s_r=other["s"], prof_r=other["prof"],
                        depth=bp["top_ball"], ball=bp, chamfer=0.0)
            return plan, ""
        return None, "too thin"
    for peg_on_p in ((True, False) if p_small else (False, True)):
        dep = min(want, room(not peg_on_p) - o["wall"])
        if dep >= max(0.8 * r, 1.0):
            if peg_on_p:
                plan.update(r_p=r, d_p=dep, s_p=+1, r_r=r + cl, d_r=dep + cl, s_r=-1)
            else:
                plan.update(r_p=r + cl, d_p=dep + cl, s_p=-1, r_r=r, d_r=dep, s_r=+1)
            plan["depth"] = dep
            return plan, ""
    return None, "too thin"


def make_pin(pin):
    ang = np.linspace(0, 2 * np.pi, pin["segs"], endpoint=False)
    r, n = pin["r"], pin["axis"]
    cham = min(0.12 * r, pin["length"] * 0.2)
    base = pin["center"] - n * pin["below"]
    ring = lambda rr, h: base + n * h + rr * (np.cos(ang)[:, None] * pin["e1"]
                                              + np.sin(ang)[:, None] * pin["e2"])
    hs = [(r - cham, 0.0), (r, cham), (r, pin["length"] - cham), (r - cham, pin["length"])]
    k = pin["segs"]
    verts = np.concatenate([ring(rr, h) for rr, h in hs]
                           + [base[None], (base + n * pin["length"])[None]])
    tris = []
    for i in range(3):
        a = np.arange(k) + i * k
        b = a + k
        tris.append(_ring_wall(a, b))
    tris.append(_disc(np.arange(k), 4 * k)[:, [0, 2, 1]])
    tris.append(_disc(np.arange(k) + 3 * k, 4 * k + 1))
    tris = np.concatenate(tris)
    cen = verts.mean(0)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    vol = (np.cross(v1 - v0, v2 - v0) * (v0 - cen)).sum()
    if vol < 0:
        tris = tris[:, [0, 2, 1]]
    return verts, tris


def signed_volume(verts, tris):
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float((np.cross(v0, v1) * v2).sum() / 6.0)
