import importlib.util
import json
import math
import os
import sys
import tempfile
import traceback

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "vibecut")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


asp = _load("vibecut_autosplit_test", os.path.join(PKG, "autosplit.py"))
psc = asp.partscan
psp = asp.partsplit
pso = asp.partsolid


def _wipe():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    bpy.context.view_layer.update()


def _obj(bm, name):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.context.view_layer.update()
    return ob


BODY_C, BODY_R = Vector((0, 0, 20)), 20.0
HEAD_C, HEAD_R = Vector((0, 0, 47)), 13.0
HAT_R, HAT_Z0, HAT_Z1 = 7.0, 55.0, 72.0
ARM_R, ARM_X0, ARM_X1, ARM_Z = 4.5, 12.0, 38.0, 26.0


def _figure(voxel=0.45, name="figure"):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=BODY_R,
                              matrix=Matrix.Translation(BODY_C))
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=HEAD_R,
                              matrix=Matrix.Translation(HEAD_C))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=HAT_R, radius2=HAT_R,
                          depth=HAT_Z1 - HAT_Z0,
                          matrix=Matrix.Translation((0, 0, (HAT_Z0 + HAT_Z1) / 2)))
    for sx in (-1, 1):
        mat = (Matrix.Translation((sx * (ARM_X0 + ARM_X1) / 2, 0, ARM_Z))
               @ Matrix.Rotation(math.radians(90), 4, 'Y'))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=ARM_R, radius2=ARM_R,
                              depth=ARM_X1 - ARM_X0, matrix=mat)
    ob = _obj(bm, name)
    ob.data.remesh_voxel_size = voxel
    ob.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    return ob


def _truth(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    d_body = np.linalg.norm(P - np.array(BODY_C), axis=1) - BODY_R
    d_head = np.linalg.norm(P - np.array(HEAD_C), axis=1) - HEAD_R
    rad = np.hypot(x, y)
    d_hat = np.maximum(rad - HAT_R, np.maximum(HAT_Z0 - z, z - HAT_Z1))
    ra = np.hypot(y, z - ARM_Z)
    d_arm = np.maximum(ra - ARM_R, np.maximum(ARM_X0 - np.abs(x), np.abs(x) - ARM_X1))
    D = np.stack([d_body, d_head, d_hat, d_arm], 1)
    k = np.argmin(np.abs(D), axis=1)
    srt = np.sort(np.abs(D), axis=1)
    clear = (srt[:, 1] - srt[:, 0]) > 1.5
    lab = np.where(k == 3, np.where(x < 0, 3, 4), k)
    return np.where(clear, lab, -1)


def _face_centres(ob):
    me = ob.data
    n = len(me.polygons)
    c = np.empty(n * 3, dtype=np.float32)
    me.polygons.foreach_get("center", c)
    return c.reshape(n, 3).astype(np.float64)


def _purity(part, truth):
    ok = truth >= 0
    main = {}
    good = 0
    for t in np.unique(truth[ok]):
        m = truth == t
        cnt = np.bincount(part[m])
        main[int(t)] = int(cnt.argmax())
        good += int(cnt.max())
    return good / max(1, int(ok.sum())), len(set(main.values())) == len(main), main


def _volume(ob):
    co, tri, _ = asp.tri_arrays(ob)
    return abs(psp.signed_volume(co.astype(np.float64), tri.astype(np.int64)))


def _scan_figure():
    ob = _figure()
    suggest = asp.scan_blocking(ob)
    return ob, suggest


def _case_scan_figure():
    fails = []
    ob, suggest = _scan_figure()
    tree = asp.load_tree(ob.data)
    truth = _truth(_face_centres(ob))
    if tree is None:
        return ["no part tree stored on the mesh"], {}
    if not (4 <= suggest <= 9):
        fails.append("suggested %d parts (want about 5)" % suggest)
    n = asp.apply_count(ob, 5)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    pur, distinct, main = _purity(part, truth)
    if n != 5:
        fails.append("asked for 5 parts, got %d" % n)
    if pur < 0.97 or not distinct:
        fails.append("5 parts do not match the figure: purity %.3f, distinct %s, %s"
                     % (pur, distinct, main))
    asp.apply_count(ob, 2)
    part2 = asp.get_face_attr(ob.data, asp.ATTR_PART)
    for t in range(5):
        m = truth == t
        share = np.bincount(part2[m]).max() / max(1, int(m.sum()))
        if share < 0.97:
            fails.append("at 2 parts, truth part %d is torn (%.2f)" % (t, share))
    if ob.data.color_attributes.get(asp.COL_ATTR) is None:
        fails.append("no colour attribute written")
    return fails, {"faces": len(ob.data.polygons), "leaves": int(tree["n"]),
                   "suggest": int(suggest), "purity": round(float(pur), 4)}


def _case_tree_ops():
    fails = []
    ob, _ = _scan_figure()
    truth = _truth(_face_centres(ob))
    asp.apply_count(ob, 5)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    _, _, main = _purity(part, truth)
    if not asp.merge_parts(ob, [main[1], main[2]]):
        fails.append("merge_parts returned False")
    if asp.n_parts(ob) != 4:
        fails.append("after combining: %d parts (want 4)" % asp.n_parts(ob))
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    lab_head = int(np.bincount(part[truth == 1]).argmax())
    if int(np.bincount(part[truth == 2]).argmax()) != lab_head:
        fails.append("head and hat are not one part after combining")
    if not asp.split_part(ob, lab_head):
        fails.append("split_part returned False on head+hat")
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    pur, distinct, _ = _purity(part, truth)
    if asp.n_parts(ob) != 5 or pur < 0.97 or not distinct:
        fails.append("dividing head+hat did not give head and hat back "
                     "(parts %d, purity %.3f)" % (asp.n_parts(ob), pur))
    asp.apply_count(ob, 500)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    if asp.split_part(ob, int(part[0])):
        fails.append("split_part divided a single cell")
    t1 = asp.load_tree(ob.data)
    a1 = t1["ma"].copy()
    asp._tree_cache.clear()
    t2 = asp.load_tree(ob.data)
    if t2 is None or not np.array_equal(a1, t2["ma"]) or t2["n"] != t1["n"]:
        fails.append("part tree did not survive dropping the cache")
    asp.apply_count(ob, 5)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    pal = asp.part_colors(ob.data, part)
    _, _, main = _purity(part, truth)
    for a, b in ((0, 1), (1, 2), (0, 3), (0, 4)):
        if np.allclose(pal[main[a]], pal[main[b]]):
            fails.append("touching parts %d and %d share a colour" % (a, b))
    return fails, {}


def _cut(ob, connector, **kw):
    S = bpy.context.scene
    S.vibecut_as_connector = connector
    kw.setdefault("method", 'SKIN')
    for k, v in kw.items():
        setattr(S, "vibecut_as_" + k, v)
    return asp.cut_model(bpy.context, ob)


def _case_cut_pegs():
    fails = []
    ob, _ = _scan_figure()
    vol0 = _volume(ob)
    asp.apply_count(ob, 5)
    made, text = _cut(ob, 'PEG', flat=False)
    if len(made) != 5 or any(o.get("vc_open_edges", 0) for o in made):
        fails.append("default cut: %d pieces: %s" % (len(made), text))
    asp.remove_pieces(ob.name)
    ob.hide_set(False)
    asp.apply_count(ob, 5)
    made, text = _cut(ob, 'PEG', flat=True)
    pieces = [o for o in made if not o.get("vc_pin")]
    if len(pieces) != 5:
        fails.append("%d pieces (want 5): %s" % (len(pieces), text))
    leaks = [o.name for o in pieces if o.get("vc_open_edges", 0)]
    if leaks:
        fails.append("pieces not closed: %s" % leaks)
    vols = [_volume(o) for o in pieces]
    if abs(sum(vols) - vol0) > 0.03 * vol0:
        fails.append("volume changed: %.0f -> %.0f" % (vol0, sum(vols)))
    caps = [json.loads(o[asp.PROP_CAPS]) for o in pieces]
    n_peg = sum(1 for cs in caps for c in cs if c["peg"])
    if n_peg < 4:
        fails.append("only %d pegs on 4 cuts: %s" % (n_peg, text))
    if not all(c["flat"] for cs in caps for c in cs):
        fails.append("a cut face is not flat")
    if not ob.hide_get():
        fails.append("the original model is still shown")
    S = bpy.context.scene
    home = [Vector(o[asp.PROP_HOME]) for o in pieces]
    S.vibecut_as_explode = 1.0
    moved = sum(1 for o, h in zip(pieces, home) if (o.location - h).length > 1.0)
    S.vibecut_as_explode = 0.0
    back = all((o.location - h).length < 1e-5 for o, h in zip(pieces, home))
    if moved < 4 or not back:
        fails.append("explode: %d pieces moved, back home %s" % (moved, back))
    folder = tempfile.mkdtemp(prefix="vc_split_")
    out = asp.export_pieces(S, ob.name, folder, True)
    if len(out) != 5 or not all(os.path.getsize(r["file"]) > 84 for r in out):
        fails.append("export wrote %d files" % len(out))
    low = [r for r in out if abs(r["size"][2]) < 0.5]
    if low:
        fails.append("a piece exported flat as a pancake: %s" % low)
    for r in out:
        os.remove(r["file"])
    os.rmdir(folder)
    n = asp.remove_pieces(ob.name)
    if n != 5 or asp.pieces_collection(ob.name) is not None:
        fails.append("remove_pieces left something behind")
    return fails, {"text": text, "volume_ratio": round(sum(vols) / vol0, 4), "pegs": n_peg}


def _case_cut_pins_studs_none():
    fails = []
    ob, _ = _scan_figure()
    vol0 = _volume(ob)
    extra = {}
    for connector in ('DOWEL', 'STUD', 'NONE'):
        asp.apply_count(ob, 5)
        ob.hide_set(False)
        made, text = _cut(ob, connector, flat=False)
        pieces = [o for o in made if not o.get("vc_pin")]
        pins = [o for o in made if o.get("vc_pin")]
        leaks = [o.name for o in pieces if o.get("vc_open_edges", 0)]
        if len(pieces) != 5 or leaks:
            fails.append("%s: %d pieces, open: %s" % (connector, len(pieces), leaks))
        vols = sum(_volume(o) for o in pieces)
        if connector == 'DOWEL':
            if len(pins) < 4:
                fails.append("DOWEL: %d loose pins (want 4)" % len(pins))
            if vols > vol0:
                fails.append("DOWEL: pieces gained volume")
        elif pins:
            fails.append("%s made loose pins" % connector)
        if connector == 'NONE' and abs(vols - vol0) > 0.02 * vol0:
            fails.append("NONE: volume changed %.0f -> %.0f" % (vol0, vols))
        extra[connector] = text.splitlines()[0]
        asp.remove_pieces(ob.name)
    asp.apply_count(ob, 5)
    ob.hide_set(False)
    made, text = _cut(ob, 'MAGNET', flat=False, magnet_d=3.0, magnet_h=1.0)
    if len(made) != 5 or any(o.get("vc_open_edges", 0) for o in made):
        fails.append("MAGNET: %d pieces: %s" % (len(made), text))
    if "4 connectors" not in text or "8 magnets" not in text:
        fails.append("MAGNET: %s" % text.splitlines()[0])
    vols = sum(_volume(o) for o in made)
    pocket = 4 * 2 * 3.14159 * 1.5 ** 2 * 1.0
    if not (0.5 * pocket < vol0 - vols < 4.0 * pocket):
        fails.append("MAGNET: pockets removed %.1f, expected about %.1f" % (vol0 - vols, pocket))
    if "Biggest piece:" not in text:
        fails.append("no biggest-piece line")
    extra['MAGNET'] = text.splitlines()[0]
    asp.remove_pieces(ob.name)
    return fails, extra


def _box(bm, lo, hi):
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    d = [b - a for a, b in zip(lo, hi)]
    bmesh.ops.create_cube(bm, size=1.0,
                          matrix=Matrix.Translation(c) @ Matrix.Diagonal((d[0], d[1], d[2], 1.0)))


def _pin_in_pocket(voxel=0.3):
    bm = bmesh.new()
    _box(bm, (-12, -12, 0), (12, 12, 4))
    for lo, hi in (((-12, -12, 3), (-4, 12, 9)), ((4, -12, 3), (12, 12, 9)),
                   ((-12, -12, 3), (12, -4, 9)), ((-12, 4, 3), (12, 12, 9))):
        _box(bm, lo, hi)
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=3.0, radius2=3.0,
                          depth=5.0, matrix=Matrix.Translation((0, 0, 5.5)))
    ob = _obj(bm, "pin")
    ob.data.remesh_voxel_size = voxel
    ob.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    return ob


def _case_borders_on_fold():
    fails = []
    ob = _pin_in_pocket()
    co, tri, _ = asp.tri_arrays(ob)
    V, T = co.astype(np.float64), tri.astype(np.int64)
    cen = V[T].mean(1)
    r = np.hypot(cen[:, 0], cen[:, 1])
    pin_true = (r < 2.6) & (cen[:, 2] > 4.5)
    Vw, Tw, keep = psc.weld(V, T)
    _, pairs, plen = psc.mesh_graph(Vw, Tw)
    fold = psc.pair_fold(Vw, Tw, pairs)
    out = {"faces": len(T)}
    share = {}
    for settle in (False, True):
        res = psc.scan(V, T, settle=settle)
        k = max(2, int(res["suggest"]))
        part = psc.labels_at(len(res["area"]), res["ma"], res["mb"], k)[res["cell"]]
        pw = part[keep]
        cut = pw[pairs[:, 0]] != pw[pairs[:, 1]]
        share[settle] = float(plen[cut & (fold > 25.0)].sum() / max(plen[cut].sum(), 1e-9))
        if not settle:
            continue
        pin = part == np.bincount(part[pin_true]).argmax()
        got = float((pin & pin_true).sum() / max(1, int(pin_true.sum())))
        if got < 0.97:
            fails.append("the pin is not one part (%.2f of it)" % got)
        if r[pin].max() > 3.5:
            fails.append("the pin's part reaches radius %.2f (the fold is at 3.0, the wall at 4.0)"
                         % r[pin].max())
        pieces = int(psc.components(pw, pairs).max()) + 1
        if pieces != len(np.unique(pw)):
            fails.append("%d parts lie in %d separate pieces" % (len(np.unique(pw)), pieces))
        out.update({"parts": k, "pin_radius": round(float(r[pin].max()), 2)})
    if share[True] < 0.75:
        fails.append("only %.0f %% of the border length lies on a fold" % (100 * share[True]))
    if share[True] < share[False] + 0.3:
        fails.append("the border step changed little: %.2f -> %.2f on a fold"
                     % (share[False], share[True]))
    out.update({"on_fold_before": round(share[False], 3), "on_fold": round(share[True], 3)})
    return fails, out


def _ball_arrays(subdiv=6, radius=20.0):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    V = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    T = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    bm.free()
    return V, T


def _where_it_went(res, L, V, T):
    model = psp.tri_area(V, T)
    wrong, got = 0.0, np.zeros(len(T))
    for p in res["parts"]:
        m = p["orig"] >= 0
        a = psp.tri_area(p["verts"], p["tris"])[m]
        o = p["orig"][m]
        np.add.at(got, o, a)
        wrong += float(a[L[o] != p["of"]].sum())
    lost = int((got < 0.7 * model - 1e-9).sum())
    return wrong / float(model.sum()), lost


def _case_cut_follows_colours():
    fails = []
    V, T = _ball_arrays()
    C = V[T].mean(1)
    L = (C[:, 2] > 6.0 + 0.9 * np.sin(5.0 * np.arctan2(C[:, 1], C[:, 0]))).astype(np.int64)
    opts = asp.cut_options(bpy.context.scene)
    opts.update(connector="NONE", flat=False, fit_gap=0.0, relief=0.0)
    res = psp.split_mesh(V, T, L, opts)
    wrong, lost = _where_it_went(res, L, V, T)
    if len(res["parts"]) != 2:
        fails.append("%d pieces (want 2)" % len(res["parts"]))
    if wrong > 0.005 or lost:
        fails.append("%.2f %% of the surface is in the other piece, %d triangles in none"
                     % (100 * wrong, lost))
    if any(p["open_edges"] for p in res["parts"]):
        fails.append("a piece is open")
    vol = sum(p["volume"] for p in res["parts"])
    ball = 4.0 / 3.0 * math.pi * 20.0 ** 3
    if abs(vol / ball - 1.0) > 0.01:
        fails.append("volume of the pieces / ball = %.4f" % (vol / ball))
    top = [p for p in res["parts"] if p["of"] == 1]
    if top and top[0]["verts"][:, 2].min() < 4.5:
        fails.append("the top piece reaches down to z = %.1f (its colour stops at 5.1)"
                     % top[0]["verts"][:, 2].min())
    bad = [c for c in res["checks"] if c["verdict"] != "cut" or c["inside"] < 0.97]
    if bad or not res["checks"]:
        fails.append("cut faces not inside the model: %s"
                     % [(c["verdict"], round(c["inside"], 2)) for c in bad])
    opts.update(flat=True)
    old = psp.split_mesh(V, T, L, opts)
    a_new = sorted(p["volume"] for p in res["parts"])[0]
    a_old = sorted(p["volume"] for p in old["parts"])[0]
    return fails, {"in_other_piece": round(wrong, 5), "teeth_straightened": res["teeth"],
                   "small_piece_volume": round(a_new, 1), "straightened": round(a_old, 1)}


def _case_cut_inlay():
    fails = []
    V, T = _ball_arrays()
    C = V[T].mean(1)
    L = (C[:, 2] > 20.0 * math.cos(math.radians(12.0))).astype(np.int64)
    area = float(psp.tri_area(V, T)[L == 1].sum())
    opts = asp.cut_options(bpy.context.scene)
    opts.update(connector="NONE", flat=False)
    res = psp.split_mesh(V, T, L, opts)
    kinds = [s["kind"] for s in res["seams"]]
    info = {"kinds": kinds, "warnings": res["warnings"]}
    if len(res["parts"]) != 2 or kinds != ["plate"]:
        fails.append("%d pieces, cut faces %s (want 2 pieces, one plate)" % (len(res["parts"]), kinds))
    else:
        plate = min(res["parts"], key=lambda p: p["volume"])
        depth = res["seams"][0]["depth"]
        info.update(depth=round(depth, 3), plate_volume=round(plate["volume"], 2),
                    patch_area=round(area, 2))
        if not 0.9 <= depth <= 1.3:
            fails.append("plate depth %.2f mm (want about 1.2)" % depth)
        if not 0.7 * area * depth < plate["volume"] < 1.2 * area * depth:
            fails.append("plate volume %.1f, patch area x depth = %.1f" % (plate["volume"], area * depth))
        if any(p["open_edges"] for p in res["parts"]):
            fails.append("a piece is open")
        vol = sum(p["volume"] for p in res["parts"])
        ball = float(psp.signed_volume(V, T))
        if abs(vol / ball - 1.0) > 0.002:
            fails.append("volume of the pieces / ball = %.4f" % (vol / ball))
        wrong, lost = _where_it_went(res, L, V, T)
        if wrong > 0.002 or lost:
            fails.append("%.2f %% of the surface in the other piece, %d triangles lost"
                         % (100 * wrong, lost))
    bm = bmesh.new()
    _box(bm, (-10, -10, 0), (10, 10, 12))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    Vb = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    Tb = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    bm.free()
    Lb = (Vb[Tb].mean(1)[:, 2] < 1e-6).astype(np.int64)
    rb = psp.split_mesh(Vb, Tb, Lb, opts)
    info["box"] = rb["warnings"]
    if len(rb["parts"]) != 1:
        fails.append("the underside of a box became a piece (%d pieces)" % len(rb["parts"]))
    return fails, info


def _case_pick_highlight():
    fails = []
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=10.0)
    ob = _obj(bm, "bands")
    me = ob.data
    z = _face_centres(ob)[:, 2]
    part = np.where(z < -3.0, 0, np.where(z < 3.0, 1, 2)).astype(np.int32)
    asp.set_face_attr(me, asp.ATTR_PART, part)

    def truth(mesh, lab):
        b = bmesh.new()
        b.from_mesh(mesh)
        b.faces.ensure_lookup_table()
        tris, edges = {}, {}
        for f in b.faces:
            q = int(lab[f.index])
            tris[q] = tris.get(q, 0) + len(f.verts) - 2
        for e in b.edges:
            labs = {int(lab[f.index]) for f in e.link_faces}
            if len(labs) > 1 or len(e.link_faces) == 1:
                for q in labs:
                    edges.setdefault(q, set()).add(frozenset(v.index for v in e.verts))
        b.free()
        return tris, edges

    def got_edges(idx, p, other=None):
        e = idx.border_edges(p, other)
        return {frozenset((int(a), int(b))) for a, b in zip(idx._ea[e], idx._eb[e])}

    idx = asp.PartIndex(me)
    idx.relabel(part)
    tris, edges = truth(me, part)
    for p in range(3):
        if idx.n_tris(p) != tris[p] or len(idx.tris(p)) != tris[p]:
            fails.append("part %d: %d triangles lit, it has %d" % (p, idx.n_tris(p), tris[p]))
        if got_edges(idx, p) != edges[p]:
            fails.append("part %d: outline has %d edges, the border has %d"
                         % (p, len(got_edges(idx, p)), len(edges[p])))
    if len(edges[1]) != 48 or len(edges[0]) != 24:
        fails.append("test model: borders are %d and %d edges (want 48 and 24)"
                     % (len(edges[1]), len(edges[0])))
    seam = got_edges(idx, 1, 2)
    if seam != (edges[1] & edges[2]) or len(seam) != 24:
        fails.append("the line between parts 1 and 2 has %d edges (want 24)" % len(seam))
    if len(idx.border(1)) != 48 or idx.border(1).shape[1:] != (2, 3):
        fails.append("border() gives %s" % (idx.border(1).shape,))
    zs = idx.border(1, 2)[:, :, 2]
    if len(zs) and (zs.min() < 2.0 or zs.max() > 5.0):
        fails.append("the line between parts 1 and 2 is not at their meeting height")
    if idx.n_tris(7) != 0 or len(idx.border(-1)) != 0:
        fails.append("a part number that does not exist lights something up")

    if not idx.same(part) or idx.same(np.zeros_like(part)):
        fails.append("same() does not tell changed parts from unchanged")
    asp.merge_parts(ob, [1, 2])
    part2 = asp.get_face_attr(me, asp.ATTR_PART)
    idx.relabel(part2)
    tris2, edges2 = truth(me, part2)
    if idx.n != 2 or got_edges(idx, 1) != edges2[1] or len(edges2[1]) != 24:
        fails.append("after Combine the outline of the new part has %d edges (want 24)"
                     % len(got_edges(idx, 1)))
    if idx.n_tris(1) != tris[1] + tris[2]:
        fails.append("after Combine the new part lights %d triangles (want %d)"
                     % (idx.n_tris(1), tris[1] + tris[2]))

    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.split_edges(bm, edges=bm.edges[:])
    ob2 = _obj(bm, "bands_unwelded")
    raw = asp.PartIndex(ob2.data)
    raw.relabel(asp.get_face_attr(ob2.data, asp.ATTR_PART))
    if len(ob2.data.vertices) <= len(me.vertices) * 3:
        fails.append("test model: the unwelded copy is still welded")
    if len(raw.border(1)) != 24 or len(raw.border(0)) != 24:
        fails.append("unwelded mesh: outline has %d edges (want 24)" % len(raw.border(1)))
    return fails, {"border_edges": len(edges[1]), "tris": tris}


def _skin(build, name, voxel=0.3):
    bm = bmesh.new()
    build(bm)
    ob = _obj(bm, name)
    ob.data.remesh_voxel_size = voxel
    ob.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    return ob


def _figure_with_insides():
    fig = _figure(name="insides")

    def room(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=8.0,
                                  matrix=Matrix.Translation(BODY_C))
        bmesh.ops.create_cube(bm, size=7.0, matrix=Matrix.Translation((-6.0, 0.0, 24.0)))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=1.3, radius2=1.3, depth=15.0,
                              matrix=Matrix.Translation((7.0, 0, 20.0))
                              @ Matrix.Rotation(math.radians(90), 4, 'Y'))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=1.3, radius2=1.3, depth=28.0,
                              matrix=Matrix.Translation((14.0, 0, 7.0)))

    cutter = _skin(room, "room")
    for o in bpy.context.selected_objects:
        o.select_set(False)
    fig.select_set(True)
    bpy.context.view_layer.objects.active = fig
    mod = fig.modifiers.new("room", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.solver = 'EXACT'
    mod.object = cutter
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter)

    def loose(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=4.0,
                                  matrix=Matrix.Translation(HEAD_C))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=1.8, radius2=1.8, depth=7.0,
                              matrix=Matrix.Translation((HEAD_C[0] + 4.0, 0, HEAD_C[2]))
                              @ Matrix.Rotation(math.radians(90), 4, 'Y'))

    inner = _skin(loose, "loose")
    for o in bpy.context.selected_objects:
        o.select_set(False)
    inner.select_set(True)
    fig.select_set(True)
    bpy.context.view_layer.objects.active = fig
    bpy.ops.object.join()
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode='OBJECT')
    return fig


def _case_hidden_inside():
    fails = []
    ob = _figure_with_insides()
    V, T, _ = asp.tri_arrays(ob)
    V = V.astype(np.float64)
    cen = V[T].mean(1)
    room = np.linalg.norm(cen - np.array(BODY_C), axis=1) < 12.5
    loose = np.linalg.norm(cen - np.array(HEAD_C), axis=1) < 9.5
    tunnel = ((np.hypot(cen[:, 1], cen[:, 2] - 20.0) < 2.2) & (cen[:, 0] > 0) & (cen[:, 0] < 16)) \
        | (np.hypot(cen[:, 0] - 14.0, cen[:, 1]) < 2.2) & (cen[:, 2] < 22)
    inside = room | loose
    outside = ~inside & ~tunnel
    if room.sum() < 2000 or loose.sum() < 500:
        return ["test model: the room has %d faces, the loose body %d" % (room.sum(), loose.sum())], {}

    Vw, Tw, keep = psc.weld(V, T)
    dark_w, tree = psc.dark_faces(Vw, Tw)
    dark = np.zeros(len(T), dtype=bool)
    dark[keep] = dark_w
    if tree is None:
        return ["no ray tree: nothing can be tested"], {}
    area = psc.tri_area(V, T)
    in_dark = float(area[inside & dark].sum() / area[inside].sum())
    out_dark = float(area[outside & dark].sum() / area[outside].sum())
    if in_dark < 0.97:
        fails.append("only %.1f %% of the hidden surface counts as hidden" % (100 * in_dark))
    if out_dark > 0.02:
        fails.append("%.1f %% of the outside counts as hidden" % (100 * out_dark))
    flipped, _ = psc.dark_faces(Vw, Tw[:, ::-1])
    if float((flipped != dark_w).mean()) > 0.005:
        fails.append("inside-out normals change what counts as hidden (%.2f %% of the faces)"
                     % (100 * float((flipped != dark_w).mean())))

    def hidden_parts(res, k):
        n = len(res["area"])
        part = psc.labels_at(n, res["ma"], res["mb"], min(k, n))[res["cell"]]
        P = int(part.max()) + 1
        tot = np.bincount(part, weights=area, minlength=P)
        hid = np.bincount(part, weights=area * inside, minlength=P)
        return int(((hid >= 0.98 * tot) & (tot > 0)).sum()), part

    old = psc.scan(V, T, hide=False)
    n_old = len(old["area"])
    old_hidden, _ = hidden_parts(old, n_old)
    if old_hidden < 1 or old["shells"] != 2:
        fails.append("test model: without the check %d hidden parts, %d bodies (want 1+, 2)"
                     % (old_hidden, old["shells"]))

    res = psc.scan(V, T)
    n = len(res["area"])
    for k in sorted({2, 3, 5, res["suggest"], n}):
        bad, part = hidden_parts(res, k)
        if bad:
            fails.append("at %d parts %d are hidden surface only" % (k, bad))
    if res["shells"] != 1:
        fails.append("bodies = %d: the body shut in the head still counts (want 1)" % res["shells"])
    if not 0.03 < res["hidden"] < 0.5:
        fails.append("hidden share reported as %.3f" % res["hidden"])
    if n >= n_old:
        fails.append("as many leaf cells as before (%d, was %d)" % (n, n_old))
    _, part5 = hidden_parts(res, 5)
    truth = np.where(outside, _truth(cen), -1)
    pur, distinct, main = _purity(part5, truth)
    if pur < 0.97 or not distinct:
        fails.append("the visible parts suffered: purity %.3f, distinct %s" % (pur, distinct))
    else:
        head_lab, body_lab = main[1], main[0]
        if np.bincount(part5[loose]).argmax() != head_lab:
            fails.append("the body shut in the head does not belong to the head")
        if np.bincount(part5[room]).argmax() != body_lab:
            fails.append("the room in the body does not belong to the body")
    return fails, {"faces": len(T), "hidden_found": round(in_dark, 3),
                   "outside_called_hidden": round(out_dark, 4), "old_hidden_parts": old_hidden,
                   "cells_before": n_old, "cells": n, "hidden_share": round(res["hidden"], 3),
                   "purity": round(pur, 3)}


def _thin_skin(p):
    sk = p.get("skin")
    return sk if sk is not None and len(sk) == len(p["tris"]) else np.zeros(len(p["tris"]), dtype=bool)


def _face_gaps(parts, reach=3.0):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    trees = [BVHTree.FromPolygons(p["verts"].tolist(), p["tris"][~_thin_skin(p)].tolist(), all_triangles=True)
             for p in parts]
    dist, area, plug = [], [], []
    for i, p in enumerate(parts):
        idx = np.nonzero(p["cut"] & ~_thin_skin(p))[0]
        tri = p["verts"][p["tris"][idx]]
        ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        for k, c in enumerate(tri.mean(1)):
            best = reach
            for j, t in enumerate(trees):
                if j != i:
                    hit = t.find_nearest(Vector(c), best)
                    if hit[0] is not None and hit[3] < best:
                        best = hit[3]
            if best >= reach:
                continue
            if p["plug"][idx[k]]:
                plug.append(best)
            else:
                dist.append(best)
                area.append(ar[k])
    return np.array(dist), np.array(area), np.array(plug)


def _share(dist, area, lo, hi):
    return float(area[(dist >= lo) & (dist <= hi)].sum() / max(area.sum(), 1e-30))


def _case_print_fit():
    fails, info = [], {}
    V, T = _ball_arrays()
    C = V[T].mean(1)
    gap, rel = 0.2, 0.3
    base = dict(asp.cut_options(bpy.context.scene))
    base.update(flat=False, plate=1.2, peg_min_r=0.75, wall=1.2, clearance=0.15)
    two = (C[:, 2] > 6.0).astype(np.int64)

    res = psp.split_mesh(V, T, two, dict(base, connector="PEG", fit_gap=0.0, relief=0.0))
    d, a, pl = _face_gaps(res["parts"])
    vol0 = sum(p["volume"] for p in res["parts"])
    cut_area = float(a.sum()) / 2.0
    if _share(d, a, 0.0, 0.005) < 0.99:
        fails.append("without a gap the cut faces do not touch (%.1f %%)" % (100 * _share(d, a, 0.0, 0.005)))
    peg_gap0 = float(np.percentile(pl, 60)) if len(pl) else -1.0

    res = psp.split_mesh(V, T, two, dict(base, connector="PEG", fit_gap=gap, relief=rel))
    d, a, pl = _face_gaps(res["parts"])
    info["gap"] = [round(float(np.percentile(d, q)), 3) for q in (5, 50, 95)]
    if any(p["open_edges"] for p in res["parts"]) or len(res["parts"]) != 2:
        fails.append("pieces open or not two: %s" % [p["open_edges"] for p in res["parts"]])
    if _share(d, a, gap - 0.02, gap + 0.02) < 0.85:
        fails.append("only %.0f %% of the cut faces are %.2f apart" % (100 * _share(d, a, gap - 0.02, gap + 0.02), gap))
    if _share(d, a, 0.0, 0.5 * gap) > 0.01:
        fails.append("%.1f %% of the cut faces are closer than half the gap" % (100 * _share(d, a, 0.0, 0.5 * gap)))
    if res["fit"]["trimmed"] != 2:
        fails.append("%d flat faces trimmed (want 2)" % res["fit"]["trimmed"])
    wall_gap = float(np.percentile(pl, 5)) if len(pl) else -1.0
    info["peg_gap"] = [round(peg_gap0, 3), round(wall_gap, 3)]
    if not 0.12 <= wall_gap <= 0.17:
        fails.append("the peg's wall is %.3f from its socket (made with 0.15)" % wall_gap)
    lost = vol0 - sum(p["volume"] for p in res["parts"])
    info["volume_lost"] = [round(lost, 1), round(cut_area * gap, 1)]
    if not 0.9 * cut_area * gap < lost < 1.25 * cut_area * gap:
        fails.append("volume taken off %.1f, cut face x gap = %.1f" % (lost, cut_area * gap))
    for p in res["parts"]:
        ts = p["tris"][~p["cut"]]
        nn = np.cross(p["verts"][ts[:, 1]] - p["verts"][ts[:, 0]], p["verts"][ts[:, 2]] - p["verts"][ts[:, 0]])
        turned = int(((nn * p["verts"][ts].mean(1)).sum(1) < -1e-9).sum())
        info.setdefault("turned", []).append(turned)
        if turned:
            fails.append("%d surface triangles next to the cut are turned over" % turned)
    r = np.concatenate([np.linalg.norm(p["verts"][np.unique(p["tris"][~p["cut"]])], axis=1)
                        for p in res["parts"]])
    info["off_ball"] = round(float(np.abs(r - 20.0).max()), 4)
    if np.abs(r - 20.0).max() > 0.03:
        fails.append("the outside moved off the ball by %.3f" % np.abs(r - 20.0).max())

    side = []
    for where in ("small", "big"):
        r2 = psp.split_mesh(V, T, two, dict(base, connector="PEG", peg_on=where))
        vols = sorted(r2["parts"], key=lambda p_: p_["volume"])
        zs = [p_["verts"][np.unique(p_["tris"][p_["plug"]])][:, 2] for p_ in vols]
        side.append("small" if zs[0].min() < 5.0 else "big" if zs[1].max() > 7.0 else "none")
    info["peg_side"] = side
    if side != ["small", "big"]:
        fails.append("peg side: asked small, big; got %s" % side)

    patch = (C[:, 2] > 20.0 * math.cos(math.radians(12.0))).astype(np.int64)
    res = psp.split_mesh(V, T, patch, dict(base, connector="NONE", fit_gap=gap, relief=rel))
    d, a, _ = _face_gaps(res["parts"])
    info["inlay_gap"] = [round(float(np.percentile(d, q)), 3) for q in (5, 50, 95)]
    if [s_["kind"] for s_ in res["seams"]] != ["plate"]:
        fails.append("the patch is not an inlay")
    elif _share(d, a, gap - 0.03, gap + 0.03) < 0.95 or res["fit"]["trimmed"]:
        fails.append("inlay: %.0f %% of its faces %.2f from the pocket, %d trimmed"
                     % (100 * _share(d, a, gap - 0.03, gap + 0.03), gap, res["fit"]["trimmed"]))
    if any(p["open_edges"] for p in res["parts"]):
        fails.append("inlay pieces open")

    big = 3.0
    res = psp.split_mesh(V, T, two, dict(base, connector="PEG", fit_gap=big, relief=0.0))
    d, a, _ = _face_gaps(res["parts"])
    info["dense_gap"] = [round(float(np.percentile(d, q)), 3) for q in (5, 50, 95)] if len(d) else None
    info["dense_skins"] = res["fit"]["skins"]
    if any(p["open_edges"] for p in res["parts"]) or len(res["parts"]) != 2:
        fails.append("dense: pieces open or not two: %s" % [p["open_edges"] for p in res["parts"]])
    if not len(d) or _share(d, a, 0.9 * big, 1.1 * big) < 0.85:
        fails.append("dense: only %.0f %% of the cut faces are %.1f apart"
                     % (100 * _share(d, a, 0.9 * big, 1.1 * big) if len(d) else 0, big))
    for p in res["parts"]:
        ts = p["tris"][~p["cut"]]
        nn = np.cross(p["verts"][ts[:, 1]] - p["verts"][ts[:, 0]], p["verts"][ts[:, 2]] - p["verts"][ts[:, 0]])
        turned = int(((nn * p["verts"][ts].mean(1)).sum(1) < -1e-9).sum())
        r = np.linalg.norm(p["verts"][np.unique(ts)], axis=1)
        if turned or np.abs(r - 20.0).max() > 0.03:
            fails.append("dense: %d surface triangles turned over, outside moved by %.3f"
                         % (turned, np.abs(r - 20.0).max()))

    res = psp.split_mesh(V, T, two, dict(base, connector="PEG", flat=True, fit_gap=gap, relief=rel))
    d, a, _ = _face_gaps(res["parts"])
    info["straightened_gap"] = round(float(np.percentile(d, 50)), 3) if len(d) else None
    if not len(d) or _share(d, a, gap - 0.02, gap + 0.02) < 0.85 or any(p["open_edges"] for p in res["parts"]):
        fails.append("with Straighten Wavy Cuts: %.0f %% of the cut faces %.2f apart, open %s"
                     % (100 * _share(d, a, gap - 0.02, gap + 0.02) if len(d) else 0, gap,
                        [p["open_edges"] for p in res["parts"]]))
    for p in res["parts"]:
        sk = _thin_skin(p)
        face = p["cut"] & ~p["plug"] & ~sk
        up = 1.0 if p["of"] == 1 else -1.0
        zf = up * p["verts"][np.unique(p["tris"][face])][:, 2]
        rim = np.intersect1d(np.unique(p["tris"][face]), np.unique(p["tris"][sk | ~p["cut"]]))
        step = float((up * p["verts"][rim][:, 2]).min() - np.percentile(zf, 5.0))
        info.setdefault("flat_rim_back", []).append(round(step, 3))
        if not 0.7 * rel < step < 1.3 * rel:
            fails.append("flat cut: the rim stands back %.3f from the face (want %.2f)" % (step, rel))
    return fails, info


def _case_one_shape():
    fails = []
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=20.0)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    ob = _obj(bm, "ball")
    suggest = asp.scan_blocking(ob)
    n = asp.apply_count(ob, 8)
    if n > 2 or suggest > 2:
        fails.append("a ball came out as %d parts (suggest %d)" % (n, suggest))
    for method in ('SKIN', 'SOLID'):
        bpy.context.scene.vibecut_as_method = method
        made, text = asp.cut_model(bpy.context, ob)
        if n <= 1 and made:
            fails.append("%s cut a one-part model into pieces" % method)
    return fails, {"parts": n, "suggest": suggest}


def _case_two_bodies():
    fails = []
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=10.0)
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=6.0,
                               matrix=Matrix.Translation((30, 0, 0)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    ob = _obj(bm, "two")
    asp.scan_blocking(ob)
    tree = asp.load_tree(ob.data)
    if tree["shells"] != 2:
        fails.append("shells = %d (want 2)" % tree["shells"])
    n = asp.apply_count(ob, 2)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    x = _face_centres(ob)[:, 0]
    if n != 2 or len(np.unique(part[x > 20])) != 1 or part[x > 20][0] == part[x < 15][0]:
        fails.append("the two bodies are not the two parts")
    made, text = _cut(ob, 'PEG')
    if len(made) != 2 or any(o.get("vc_open_edges", 0) for o in made):
        fails.append("cut: %d pieces: %s" % (len(made), text))
    asp.remove_pieces(ob.name)
    ob.hide_set(False)
    made, text2 = _cut(ob, 'PEG', method='SOLID', detail='FAST')
    if len(made) != 2 or any(o.get("vc_open_edges", 0) for o in made):
        fails.append("clean cut: %d pieces: %s" % (len(made), text2))
    return fails, {"text": text}


def _case_register():
    fails = []
    S = bpy.types.Scene
    had = hasattr(S, "vibecut_as_count")
    if had:
        asp.unregister_props()
    asp.register_props()
    asp.register()
    if not hasattr(bpy.types, "VIBECUT_PT_autosplit"):
        fails.append("panel not registered")
    for op in ("as_scan", "as_natural", "as_colors", "as_pick", "as_from_selection",
               "as_from_materials", "as_cut", "as_reset", "as_export"):
        if not hasattr(bpy.ops.vibecut, op):
            fails.append("operator missing: " + op)
    ob = _figure(voxel=0.8, name="fig_op")
    with bpy.context.temp_override(active_object=ob, object=ob, selected_objects=[ob]):
        r = bpy.ops.vibecut.as_scan()
    if r != {'FINISHED'} or not asp.has_tree(ob.data):
        fails.append("vibecut.as_scan did not finish: %s" % r)
    if "parts" not in bpy.context.scene.vibecut_as_status.lower():
        fails.append("status text: %r" % bpy.context.scene.vibecut_as_status)
    asp.unregister()
    if hasattr(bpy.types, "VIBECUT_PT_autosplit"):
        fails.append("panel still registered after unregister")
    return fails, {}


def _case_from_selection():
    fails = []
    asp.register()
    ob, _ = _scan_figure()
    asp.apply_count(ob, 5)
    part0 = asp.get_face_attr(ob.data, asp.ATTR_PART).copy()
    x = _face_centres(ob)
    n_want = 5
    for ax, q in ((2, 0.5), (1, 0.5), (0, 0.5), (2, 0.3), (0, 0.3)):
        pick = x[:, ax] > np.quantile(x[:, ax], q)
        want = part0.copy()
        want[pick] = int(part0.max()) + 1
        n_want = len(np.unique(want))
        if n_want != 5:
            break
    if n_want == 5:
        fails.append("test set-up: no selection changes the part count")
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        in_edit = asp.get_face_attr(ob.data, asp.ATTR_PART)
        if in_edit is None or not np.array_equal(in_edit, part0):
            fails.append("parts cannot be read in Edit Mode")
        if asp.n_parts(ob) != 5:
            fails.append("n_parts in Edit Mode: %d (want 5)" % asp.n_parts(ob))
        bpy.ops.mesh.select_all(action='DESELECT')
        r = bpy.ops.vibecut.as_from_selection()
        if r != {'CANCELLED'} or bpy.context.mode != 'EDIT_MESH':
            fails.append("nothing selected: %s, mode %s" % (r, bpy.context.mode))
        bm = bmesh.from_edit_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        for i in np.nonzero(pick)[0].tolist():
            bm.faces[i].select_set(True)
        bmesh.update_edit_mesh(ob.data)
        bpy.context.scene.vibecut_as_status = ""
        r = bpy.ops.vibecut.as_from_selection()
        if r != {'FINISHED'}:
            fails.append("vibecut.as_from_selection: %s" % r)
        if bpy.context.mode != 'EDIT_MESH':
            fails.append("left Edit Mode (%s)" % bpy.context.mode)
        text = bpy.context.scene.vibecut_as_status
        if ("Now %d parts" % n_want) not in text:
            fails.append("status %r (want %d parts)" % (text, n_want))
        if asp.n_parts(ob) != n_want:
            fails.append("n_parts in Edit Mode after: %d (want %d)"
                         % (asp.n_parts(ob), n_want))
    finally:
        if bpy.context.mode == 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='OBJECT')
        asp.unregister()
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)
    new = np.unique(part[pick])
    if len(new) != 1 or (part[~pick] == new[0]).any():
        fails.append("the selected faces are not one part of their own")
    if len(np.unique(part)) != n_want:
        fails.append("%d parts after (want %d)" % (len(np.unique(part)), n_want))
    return fails, {"before": 5, "after": int(n_want)}


def _case_cut_ball_joints():
    fails = []
    ob, _ = _scan_figure()
    asp.apply_count(ob, 5)
    gap, snap = 0.2, 0.06
    made, text = _cut(ob, 'BALL', flat=True, clearance=gap, ball_snap=snap, fit_gap=0.0, relief=0.0)
    bpy.context.scene.vibecut_as_fit_gap, bpy.context.scene.vibecut_as_relief = 0.15, 0.2
    if len(made) != 5 or any(o.get("vc_open_edges", 0) for o in made):
        fails.append("%d pieces: %s" % (len(made), text))
    if "4 ball joints" not in text:
        fails.append(text.splitlines()[0])
    res = asp.LAST["res"]
    parts = {p["label"]: p for p in res["parts"]}
    seen = 0
    for sm in res["seams"]:
        if sm["connector"] != "BALL":
            continue
        seen += 1
        info = sm["ball"]
        c3, n = sm["c3"], sm["axis"]
        ball_lab, sock_lab = (sm["p"], sm["mate"]) if sm["peg_on_p"] else (sm["mate"], sm["p"])
        out = n if sm["peg_on_p"] else -n
        def near_axis(lab):
            v = parts[lab]["verts"].astype(np.float64) - c3
            h = v @ out
            rad = np.linalg.norm(v - h[:, None] * out, axis=1)
            keep = (rad < sm["r_hole"] + 1e-6) & (h > -1e-6) & (h < info["top_socket"] + 1e-6)
            return h[keep], rad[keep]
        hb, rb_ = near_axis(ball_lab)
        hs, rs_ = near_axis(sock_lab)
        centre = info["zc"]
        d_ball = np.sqrt((hb - centre) ** 2 + rb_ ** 2)[hb > 1e-6]
        d_sock = np.sqrt((hs - centre) ** 2 + rs_ ** 2)[hs > 1e-6]
        mouth = rs_[np.abs(hs) < 1e-6].min()
        if len(d_ball) < 100 or len(d_sock) < 100:
            fails.append("joint %d: too few points (%d, %d)" % (seen, len(d_ball), len(d_sock)))
            continue
        R = float(np.median(d_ball))
        if d_ball.max() - d_ball.min() > 1e-3 * R:
            fails.append("joint %d: the ball is not round (%.4f..%.4f)" % (seen, d_ball.min(), d_ball.max()))
        if abs(float(np.median(d_sock)) - R - gap) > 0.02 * gap + 1e-4:
            fails.append("joint %d: room - ball = %.4f, want the gap %.2f"
                         % (seen, float(np.median(d_sock)) - R, gap))
        if abs(mouth - R * (1 - snap)) > 1e-3 * R:
            fails.append("joint %d: mouth radius %.4f, want %.4f" % (seen, mouth, R * (1 - snap)))
        widest = float(rb_[hb > 1e-6].max())
        if not (mouth < widest - 1e-6):
            fails.append("joint %d: the mouth is not narrower than the ball" % seen)
        if abs(widest - R) > 0.02 * R:
            fails.append("joint %d: widest ring %.4f, ball radius %.4f" % (seen, widest, R))
    if seen != 4:
        fails.append("%d ball joints in the cut result (want 4)" % seen)
    return fails, {"text": text.splitlines()[0]}


def _two_on_ball(subdiv=5, radius=20.0):
    V, T = _ball_arrays(subdiv, radius)
    tilt = np.array([0.2, 0.1, 1.0])
    tilt /= np.linalg.norm(tilt)
    L = ((V[T].mean(1) @ tilt) > 4.0).astype(np.int64)
    return V, T, L, tilt


def _piece_tree(p, sel=None):
    from mathutils.bvhtree import BVHTree
    t = p["tris"] if sel is None else p["tris"][sel]
    return BVHTree.FromPolygons(p["verts"].tolist(), t.tolist(), all_triangles=True)


def _inside(tree, pts, eps=1e-4):
    from mathutils import Vector
    dirs = [Vector(d).normalized() for d in ((0.31, 0.52, 0.80), (-0.71, 0.27, -0.65), (0.43, -0.86, 0.27))]
    out = np.zeros(len(pts), dtype=bool)
    for i, q in enumerate(pts):
        votes = 0
        for d in dirs:
            o, n = Vector(q), 0
            while n < 64:
                hit = tree.ray_cast(o, d)
                if hit[0] is None:
                    break
                n += 1
                o = hit[0] + d * eps
            votes += n & 1
        out[i] = votes >= 2
    return out


def _solid_gaps(res):
    from mathutils import Vector
    P = res["parts"]
    trees = [_piece_tree(p, p["cut"]) if p["cut"].any() else None for p in P]
    face, plug = [], []
    for i, p in enumerate(P):
        idx = np.flatnonzero(p["cut"])[::3]
        for k, c in zip(idx, p["verts"][p["tris"][idx]].mean(1)):
            best = 5.0
            for j, t in enumerate(trees):
                if j != i and t is not None:
                    hit = t.find_nearest(Vector(c), best)
                    if hit[0] is not None and hit[3] < best:
                        best = hit[3]
            if best < 5.0:
                (plug if p["plug"][k] else face).append(best)
    return np.array(face), np.array(plug)


def _case_solid_fit():
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    fails, info = [], {}
    if not pso.available():
        return ["this Blender has no OpenVDB for Python"], {}
    V, T, L, tilt = _two_on_ball()
    ball = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    vol0 = abs(pso.signed_volume(V, T))
    gap, cl = 0.2, 0.15
    base = dict(grid=200, fit_gap=gap, relief=0.0, clearance=cl, connector="PEG")

    def cut(**kw):
        res = pso.split_solid(V, T, L, dict(base, **kw))
        tag = ",".join("%s=%s" % kv for kv in kw.items()) or "peg"
        if len(res["parts"]) != 2:
            fails.append("%s: %d pieces" % (tag, len(res["parts"])))
        if any(p["open_edges"] for p in res["parts"]):
            fails.append("%s: a piece is not closed" % tag)
        return res, tag

    res, tag = cut()
    h = res["grid"]["voxel"]
    face, plug = _solid_gaps(res)
    lo, mid, hi = np.percentile(face, [5, 50, 95])
    info["face_gap"] = [round(float(x), 3) for x in (lo, mid, hi)]
    if not (gap - 0.02 <= lo and mid <= gap + 0.03 and hi <= gap + 0.06):
        fails.append("gap between the cut faces %.3f / %.3f / %.3f (5, 50, 95 %%), set %.2f" % (lo, mid, hi, gap))
    if [s["connector"] for s in res["seams"]] != ["PEG"] or not len(plug):
        fails.append("no peg on the cut: %s" % res["seams"])
    else:
        info["peg_gap"] = [round(float(x), 3) for x in np.percentile(plug, [1, 50])]
        if not (cl - 0.03 <= np.percentile(plug, 1) <= cl + 0.03):
            fails.append("peg to socket %.3f at the nearest, set %.2f" % (np.percentile(plug, 1), cl))
    far = 0.0
    for p in res["parts"]:
        out = p["verts"][p["tris"][~p["cut"]]].mean(1)[::5]
        far = max(far, max(ball.find_nearest(Vector(c))[3] for c in out))
    info["outside_off"] = round(far, 3)
    if far > 0.75 * h:
        fails.append("the outside moved %.3f off the model (grid step %.3f)" % (far, h))
    vols = sorted(p["volume"] for p in res["parts"])
    area = math.pi * (20.0 ** 2 - 4.0 ** 2)
    info["volume"] = round(sum(vols) / vol0, 4)
    if abs(sum(vols) - (vol0 - area * gap)) > 0.006 * vol0:
        fails.append("volume: pieces %.0f, model %.0f less the gap %.0f" % (sum(vols), vol0, area * gap))
    small = min(res["parts"], key=lambda p: p["volume"])
    big = max(res["parts"], key=lambda p: p["volume"])
    if not any(c["peg"] for c in small["caps"]) or any(c["peg"] for c in big["caps"]):
        fails.append("the peg is not on the smaller piece")
    if not any(c["flat"] for c in big["caps"]):
        fails.append("the cut face is not flat")
    for p, q in ((small, big), (big, small)):
        pts = p["verts"][::max(len(p["verts"]) // 400, 1)]
        n = int(_inside(_piece_tree(q), pts).sum())
        if n:
            fails.append("%d of %d points of one piece lie inside the other" % (n, len(pts)))

    r2, tag = cut(peg_on="big")
    big2 = max(r2["parts"], key=lambda p: p["volume"])
    small2 = min(r2["parts"], key=lambda p: p["volume"])
    if not any(c["peg"] for c in big2["caps"]) or any(c["peg"] for c in small2["caps"]):
        fails.append("Peg on Bigger Piece: the peg did not move")
    if not (big2["volume"] > big["volume"] and small2["volume"] < small["volume"]):
        fails.append("Peg on Bigger Piece: the volumes did not change hands")

    r3, tag = cut(relief=0.6)
    f3, _ = _solid_gaps(r3)
    if not (abs(np.median(f3) - gap) < 0.04 and np.percentile(f3, 97) > gap + 0.25):
        fails.append("trim 0.6: gap middle %.3f, 97 %% %.3f" % (np.median(f3), np.percentile(f3, 97)))
    if not sum(p["volume"] for p in r3["parts"]) < sum(vols) - 5.0:
        fails.append("trim 0.6 took nothing off")

    r4, tag = cut(connector="DOWEL")
    if len(r4["pins"]) != 1 or r4["seams"][0]["connector"] != "DOWEL":
        fails.append("loose pin: %s" % r4["seams"])
    else:
        pin = r4["pins"][0]
        v, t = psp.make_pin(pin)
        both = [_piece_tree(p) for p in r4["parts"]]
        n_in = sum(int(_inside(tr, v).sum()) for tr in both)
        if n_in:
            fails.append("loose pin: %d of its points lie in the plastic" % n_in)
        d = min(tr.find_nearest(Vector(c))[3] for tr in both for c in v[::3])
        if not (cl - 0.06 <= d <= cl + 0.06):
            fails.append("loose pin: %.3f from its hole at the nearest, set %.2f" % (d, cl))
        if not sum(p["volume"] for p in r4["parts"]) < sum(p["volume"] for p in res["parts"]) - 20:
            fails.append("loose pin: no holes made")
    r5, tag = cut(connector="MAGNET", magnet_r=3.0, magnet_h=2.0)
    if r5["seams"][0]["connector"] != "MAGNET":
        fails.append("magnet: %s" % r5["seams"])
    else:
        pocket = math.pi * (3.0 + cl) ** 2 * (2.0 + cl)
        r0, _ = cut(connector="NONE")
        took = sum(p["volume"] for p in r0["parts"]) - sum(p["volume"] for p in r5["parts"])
        info["magnet_pockets"] = round(took / pocket, 3)
        if not (1.75 <= took / pocket <= 2.25):
            fails.append("magnet: the two pockets hold %.2f pockets' worth" % (took / pocket))
    r6, tag = cut(connector="BALL", ball_snap=0.06)
    if r6["seams"][0]["connector"] != "BALL":
        fails.append("ball joint: %s" % r6["seams"])
    else:
        sp = r6["connectors"][0]
        rb, rc, zc = sp["rb"] * h, sp["rc"] * h, sp["zc"] * h
        centre = sp["world"] + sp["n"] * zc
        carrier = next(p for p in r6["parts"] if any(c["peg"] for c in p["caps"]))
        other = next(p for p in r6["parts"] if p is not carrier)
        def radii(p):
            c = p["verts"][p["tris"][p["plug"]]].mean(1)
            along = (c - sp["world"]) @ sp["n"]
            return np.linalg.norm(c - centre, axis=1), along
        rr, al = radii(carrier)
        on_ball = rr[al > 0.35 * rb]
        info["ball"] = [round(float(x), 3) for x in (rb, on_ball.min(), on_ball.max())]
        if not (len(on_ball) and abs(on_ball.max() - rb) < 0.6 * h and on_ball.min() > rb - 0.8 * h):
            fails.append("the ball is not round: radius %.3f, measured %.3f .. %.3f" % (rb, on_ball.min(), on_ball.max()))
        rr2, al2 = radii(other)
        room = rr2[al2 > 0.35 * rb]
        if not (len(room) and abs(np.median(room) - rc) < 0.5 * h):
            fails.append("the socket's room is %.3f, ball %.3f + gap %.2f" % (np.median(room), rb, cl))
        cc = other["verts"][other["tris"][other["cut"]]].mean(1) - sp["world"]
        al3 = cc @ sp["n"]
        side = np.linalg.norm(cc - np.outer(al3, sp["n"]), axis=1)
        mouth = side[np.abs(al3) < 2.5 * h]
        info["ball_mouth"] = round(float(mouth.min()), 3) if len(mouth) else None
        if not (len(mouth) and rb * (1 - 2 * 0.06) < mouth.min() < rb * (1 - 0.4 * 0.06)):
            fails.append("the socket's mouth (%s) is not narrower than the ball (%.3f) by the snap" % (info["ball_mouth"], rb))
    cap = math.pi * 16.0 ** 2 * (3 * 20.0 - 16.0) / 3.0 - 0.5 * gap * area
    info["cap_volume"] = []
    for g in (100, 200):
        rg, tag = cut(connector="NONE", grid=g)
        v = min(p["volume"] for p in rg["parts"])
        info["cap_volume"].append(round(v / cap, 3))
        if abs(v - cap) > 0.05 * cap:
            fails.append("grid %d: the small piece holds %.0f, the cap is %.0f" % (g, v, cap))
    r7, tag = cut(segs=6)
    if r7["seams"][0]["connector"] != "PEG":
        fails.append("hexagon peg: %s" % r7["seams"])

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=30.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=15, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    Vc = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    Tc = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    bm.free()
    cc = Vc[Tc].mean(1)
    Lc = np.where(cc[:, 2] < 0, 0, np.where(cc[:, 0] < 0, 1, 2)).astype(np.int64)
    rc3 = pso.split_solid(Vc, Tc, Lc, dict(base, grid=120))
    kinds = sorted((s_["connector"], s_["skipped"]) for s_ in rc3["seams"])
    info["three_touching"] = kinds
    if len(rc3["parts"]) != 3 or kinds != [("NONE", "not needed"), ("PEG", ""), ("PEG", "")]:
        fails.append("three pieces that all touch: %d pieces, cuts %s" % (len(rc3["parts"]), kinds))
    rc4 = pso.split_solid(Vc, Tc, Lc, dict(base, grid=120, connector="MAGNET", magnet_r=3.0, magnet_h=2.0))
    if [s_["connector"] for s_ in rc4["seams"]] != ["MAGNET"] * 3:
        fails.append("three pieces that all touch, magnets: %s" % rc4["seams"])
    vol_c = sum(p["volume"] for p in rc3["parts"])
    if not (0.985 * 27000 < vol_c < 27000):
        fails.append("the cube's three pieces hold %.0f of 27000" % vol_c)

    c = V[T].mean(1)
    keep = ~((np.linalg.norm(c - [20, 0, 0], axis=1) < 3.0) | (np.linalg.norm(c - [0, 0, 20], axis=1) < 3.0))
    r8 = pso.split_solid(V, T[keep], L[keep], base)
    if len(r8["parts"]) != 2 or abs(sum(p["volume"] for p in r8["parts"]) - sum(vols)) > 0.01 * vol0:
        fails.append("with two holes: %d pieces, volume %.0f (closed model %.0f)" % (
            len(r8["parts"]), sum(p["volume"] for p in r8["parts"]), sum(vols)))
    if not any("hole" in w for w in r8["warnings"]):
        fails.append("with two holes: no word about them")
    Vs, Ts = V[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)
    r9 = pso.split_solid(Vs, Ts, L, base)
    if len(r9["parts"]) != 2 or abs(sum(p["volume"] for p in r9["parts"]) - sum(vols)) > 0.002 * vol0:
        fails.append("unwelded mesh: %d pieces" % len(r9["parts"]))
    half = c[:, 2] > 0
    r10 = pso.split_solid(V, T[half & (c[:, 0] > 0)], L[half & (c[:, 0] > 0)], base)
    if r10["parts"] and sum(p["volume"] for p in r10["parts"]) > 0.6 * vol0:
        fails.append("an open quarter shell came out as a solid")
    return fails, info


def _case_solid_figure():
    fails, info = [], {}
    if not pso.available():
        return ["this Blender has no OpenVDB for Python"], {}
    S = bpy.context.scene
    ob, _ = _scan_figure()
    vol0 = _volume(ob)
    asp.apply_count(ob, 5)
    made, text = _cut(ob, 'PEG', method='SOLID', detail='FAST', fit_gap=0.15, relief=0.2)
    pieces = [o for o in made if not o.get("vc_pin")]
    info["text"] = text.splitlines()[0]
    if len(pieces) != 5 or any(o.get("vc_open_edges", 0) for o in pieces):
        fails.append("%d pieces: %s" % (len(pieces), text))
    if "4 connectors" not in text or "Clean Cut" not in text or "watertight" not in text:
        fails.append("status: %s" % text)
    vols = [_volume(o) for o in pieces]
    info["volume"] = round(sum(vols) / vol0, 4)
    if not (0.97 * vol0 < sum(vols) <= 1.001 * vol0):
        fails.append("volume %.0f -> %.0f" % (vol0, sum(vols)))
    res = asp.LAST["res"]
    if res.get("method") != 'SOLID':
        fails.append("the panel did not use the Clean Cut")
    co, tri, tp = asp.tri_arrays(ob)
    part = asp.get_face_attr(ob.data, asp.ATTR_PART)[tp]
    from mathutils.bvhtree import BVHTree
    model = BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)
    wrong = total = 0
    for p in res["parts"]:
        out = p["verts"][p["tris"][~p["cut"]]].mean(1)[::7]
        for c in out:
            hit = model.find_nearest(Vector(c))
            total += 1
            wrong += int(part[hit[2]] != p["label"])
    info["outside_in_wrong_piece"] = round(wrong / max(total, 1), 4)
    if wrong > 0.01 * total:
        fails.append("%.1f %% of the pieces' outside lies on another part" % (100.0 * wrong / total))
    trees = [_piece_tree(p) for p in res["parts"]]
    hits = 0
    for i, p in enumerate(res["parts"]):
        pts = p["verts"][::max(len(p["verts"]) // 150, 1)]
        for j, t in enumerate(trees):
            if j != i:
                hits += int(_inside(t, pts).sum())
    if hits:
        fails.append("%d points of a piece lie inside another piece" % hits)
    face, plug = _solid_gaps(res)
    info["face_gap"] = [round(float(x), 3) for x in np.percentile(face, [5, 50])]
    if not (0.11 <= np.percentile(face, 5) and np.median(face) <= 0.22):
        fails.append("gap between cut faces %s (set 0.15)" % info["face_gap"])
    home = [Vector(o[asp.PROP_HOME]) for o in pieces]
    S.vibecut_as_explode = 1.0
    moved = sum(1 for o, hm in zip(pieces, home) if (o.location - hm).length > 1.0)
    S.vibecut_as_explode = 0.0
    if moved < 4:
        fails.append("explode moved %d pieces" % moved)
    folder = tempfile.mkdtemp(prefix="vc_solid_")
    out = asp.export_pieces(S, ob.name, folder, True)
    if len(out) != 5 or not all(os.path.getsize(r["file"]) > 84 for r in out):
        fails.append("export wrote %d files" % len(out))
    for r in out:
        os.remove(r["file"])
    tl = _load("vibecut_tools_for_split", os.path.join(PKG, "tools.py"))
    bpy.context.view_layer.update()
    was = [np.array(o.matrix_world) for o in pieces]
    rep = tl.print_layout(list(pieces), S)
    laid = [np.array(o.matrix_world) for o in pieces]
    low = []
    for o in pieces:
        P = np.array([v.co[:] for v in o.data.vertices]) @ np.array(o.matrix_world)[:3, :3].T \
            + np.array(o.matrix_world)[:3, 3]
        low.append(float(P[:, 2].min()))
    info["layout_beds"] = rep["beds"]
    if rep["beds"] != 1 or max(abs(z) for z in low) > 1e-3:
        fails.append("print layout: %d beds, lowest points %s" % (rep["beds"], np.round(low, 3)))
    S.vibecut_as_explode = 1.0
    bpy.context.view_layer.update()
    if any(np.abs(np.array(o.matrix_world) - m).max() > 1e-6 for o, m in zip(pieces, laid)):
        fails.append("Explode moved pieces that are laid out for printing")
    S.vibecut_as_explode = 0.0
    out = asp.export_pieces(S, ob.name, folder, True)
    tall = {o.name: float(d["size"][2]) for o, d in zip(sorted(pieces, key=lambda o: o.name), out)}
    want = {d["name"]: d["size"][2] for d in rep["pieces"]}
    if len(out) != 5 or any(abs(tall[k] - want[k]) > 0.02 for k in want):
        fails.append("export of laid-out pieces: heights %s, laid %s" % (tall, want))
    for r in out:
        os.remove(r["file"])
    n_back = tl.layout_back()
    if n_back != 5 or any(np.abs(np.array(o.matrix_world) - m).max() > 1e-5 for o, m in zip(pieces, was)):
        fails.append("Back to Assembled did not put the pieces home (%d back, off by %s)" % (
            n_back, [round(float(np.abs(np.array(o.matrix_world) - m).max()), 6) for o, m in zip(pieces, was)]))
    os.rmdir(folder)
    asp.remove_pieces(ob.name)

    _wipe()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, -6)) @ Matrix.Diagonal((40, 40, 12, 1)))
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=9.0, matrix=Matrix.Translation((0, 0, 7)))
    grip = _obj(bm, "grip")
    bpy.ops.mesh.primitive_torus_add(major_radius=11.0, minor_radius=3.5, major_segments=64,
                                     minor_segments=24, location=(0, 0, 3))
    tor = bpy.context.view_layer.objects.active
    tor.select_set(True)
    grip.select_set(True)
    bpy.context.view_layer.objects.active = grip
    bpy.ops.object.join()
    grip.data.remesh_voxel_size = 0.4
    grip.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    co, tri, tp = asp.tri_arrays(grip)
    c = co[tri].mean(1)
    rad = np.linalg.norm(c[:, :2], axis=1)
    in_ball = np.linalg.norm(c - [0, 0, 7], axis=1) < 9.15
    in_ring = (np.hypot(rad - 11.0, c[:, 2] - 3.0) < 3.65) & ~in_ball
    L = np.where(in_ball, 1, np.where(in_ring, 2, 0)).astype(np.int64)
    vol0 = abs(pso.signed_volume(co, tri))
    r = pso.split_solid(co, tri, L, dict(grid=200, connector="NONE", fit_gap=0.15))
    labels = sorted(p["label"] for p in r["parts"])
    if labels != [0, 1, 2] or any(p["open_edges"] for p in r["parts"]):
        fails.append("ball / ring / block: pieces %s" % labels)
    else:
        trees = [_piece_tree(p) for p in r["parts"]]
        hits = 0
        for i, p in enumerate(r["parts"]):
            pts = p["verts"][::max(len(p["verts"]) // 200, 1)]
            for j, t in enumerate(trees):
                if j != i:
                    hits += int(_inside(t, pts).sum())
        if hits:
            fails.append("ball / ring / block: %d points of a piece inside another" % hits)
        tot = sum(p["volume"] for p in r["parts"])
        info["grip_volume"] = round(tot / vol0, 4)
        if not (0.96 * vol0 < tot <= 1.001 * vol0):
            fails.append("ball / ring / block: volume %.0f -> %.0f" % (vol0, tot))
        pb = next(p for p in r["parts"] if p["label"] == 1)
        cc = pb["verts"][pb["tris"][pb["cut"]]].mean(1)
        tn = pb["verts"][pb["tris"]]
        nrm = np.cross(tn[:, 1] - tn[:, 0], tn[:, 2] - tn[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
        adj = psp.adjacency(pb["tris"], len(pb["verts"]))[0]
        both = pb["cut"][adj[:, 0]] & pb["cut"][adj[:, 1]]
        turn = np.degrees(np.arccos(np.clip((nrm[adj[both, 0]] * nrm[adj[both, 1]]).sum(1), -1, 1)))
        info["grip_cut_turn_deg"] = [round(float(x), 1) for x in np.percentile(turn, [50, 99])]
        if np.percentile(turn, 99) > 40.0:
            fails.append("ball / ring / block: the ball's cut face is rough (99 %% of the turns "
                         "between its triangles under %.0f degrees)" % np.percentile(turn, 99))
    return fails, info


CASES = [
    ("split_register", _case_register),
    ("split_scan_figure", _case_scan_figure),
    ("split_tree_ops", _case_tree_ops),
    ("split_borders_on_fold", _case_borders_on_fold),
    ("split_from_selection", _case_from_selection),
    ("split_cut_pegs", _case_cut_pegs),
    ("split_cut_pins_studs_none", _case_cut_pins_studs_none),
    ("split_cut_ball_joints", _case_cut_ball_joints),
    ("split_cut_follows_colours", _case_cut_follows_colours),
    ("split_print_fit", _case_print_fit),
    ("split_cut_inlay", _case_cut_inlay),
    ("split_pick_highlight", _case_pick_highlight),
    ("split_hidden_inside", _case_hidden_inside),
    ("split_solid_fit", _case_solid_fit),
    ("split_solid_figure", _case_solid_figure),
    ("split_one_shape", _case_one_shape),
    ("split_two_bodies", _case_two_bodies),
]


def run(results):
    if not hasattr(bpy.types.Scene, "vibecut_as_count"):
        asp.register_props()
    only = [x for x in os.environ.get("VC_CASE", "").split(",") if x]
    for name, fn in CASES:
        if only and name not in only:
            continue
        _wipe()
        entry = {"case": name}
        try:
            fails, extra = fn()
            entry.update({"ok": not fails, "failures": fails})
            entry.update(extra)
        except Exception as e:
            entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-1800:]})
        results.append(entry)
        print("CASE_RESULT " + json.dumps(entry, default=str))
        sys.stdout.flush()
    _wipe()
