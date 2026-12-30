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
prg = asp.partseam
pln = asp.partline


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
    made, text2 = _cut(ob, 'PEG', method='SOLID')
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


def _overlap(parts, tree_of, most, deep=0.01):
    n = 0
    for i, p in enumerate(parts):
        pts = p["verts"][::max(len(p["verts"]) // most, 1)]
        for j, t in enumerate(tree_of):
            if j != i:
                bad = pts[_inside(t, pts)]
                n += sum(t.find_nearest(Vector(q))[3] > deep for q in bad)
    return n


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


def _tilt_off(P, tilt):
    return P @ tilt - 4.0


def _rim(p):
    t, n = p["tris"], len(p["verts"])
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    c = np.tile(p["cut"], 3)
    o = np.argsort(e[:, 0] * np.int64(n) + e[:, 1], kind="stable")
    e, c = e[o], c[o]
    e, c = e[::2], c[::2] != c[1::2]
    return p["verts"][e[c]].mean(1)


def _border(V, T, L):
    pairs, ev = pln.adjacency(T, len(V))
    return V[ev[L[pairs[:, 0]] != L[pairs[:, 1]]]].mean(1)


def _case_line():
    fails, info = [], {}
    z = (20.0 ** 2 - 14.0 ** 2 + 26.0 ** 2) / 52.0
    _wipe()
    bm = bmesh.new()
    for c, q in ((0.0, 20.0), (26.0, 14.0)):
        bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=q,
                                  matrix=Matrix.Translation((0, 0, c)))
    ob = _obj(bm, "snowman")
    for name, turn in (("straight", (0, 0, 0)), ("tilted", (0.5, 0.3, 0.0))):
        R_ = Matrix.Rotation(turn[0], 4, 'X') @ Matrix.Rotation(turn[1], 4, 'Y')
        me = ob.data.copy()
        me.transform(R_)
        o2 = bpy.data.objects.new("s2", me)
        bpy.context.scene.collection.objects.link(o2)
        bpy.context.view_layer.objects.active = o2
        me.remesh_voxel_size = 0.5
        me.remesh_voxel_adaptivity = 0.0
        bpy.ops.object.voxel_remesh()
        co, tri, _ = asp.tri_arrays(o2)
        co = co @ np.array(R_.to_3x3())
        c = co[tri].mean(1)
        rng = np.random.default_rng(3)
        L = (c[:, 2] + rng.normal(0, 0.25, len(c)) > z).astype(np.int64)
        ln = pln.smooth_line(co, tri, L)

        def off(x):
            return np.abs(x[:, 2] - z)
        was, now = off(_border(co, tri, L)), off(_border(ln["V"], ln["T"], ln["L"]))
        info[name] = dict(before=[round(float(q), 3) for q in (was.mean(), was.max())],
                          after=[round(float(q), 3) for q in (now.mean(), now.max())])
        if now.mean() > 0.08 or now.mean() > 0.35 * was.mean() or now.max() > 0.25:
            fails.append("%s: the line lies %.3f (at most %.3f) from the crease, the triangles' border %.3f"
                         % (name, now.mean(), now.max(), was.mean()))
        if prg.open_edges(ln["T"], len(ln["V"])):
            fails.append("%s: drawing the line tore the mesh" % name)
        if len(np.unique(ln["L"])) != 2:
            fails.append("%s: a part got lost" % name)
        a = pln.tri_area(co, tri)
        b = np.bincount(ln["parent"], weights=pln.tri_area(ln["V"], ln["T"]), minlength=len(tri))
        if np.abs(a - b).max() > 1e-6:
            fails.append("%s: the triangles were not only divided" % name)
    return fails, info


def _case_solid_fit():
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    V, T, L, tilt = _two_on_ball()
    ball = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    vol0 = abs(prg.signed_volume(V, T))
    gap = 0.2
    base = dict(grid=200, fit_gap=gap)
    area = math.pi * (20.0 ** 2 - 4.0 ** 2)

    def cut(tag, V_=V, T_=T, L_=L, want=2, **kw):
        res = prg.split_seams(V_, T_, L_, dict(base, **kw))
        if len(res["parts"]) != want:
            fails.append("%s: %d pieces (want %d) %s" % (tag, len(res["parts"]), want, res["warnings"]))
        if any(p["open_edges"] for p in res["parts"]):
            fails.append("%s: a piece is not closed" % tag)
        return res, sum(p["volume"] for p in res["parts"])

    res, vol = cut("ball")
    face, _ = _solid_gaps(res)
    lo, mid, hi = np.percentile(face, [5, 50, 95])
    info["face_gap"] = [round(float(x), 3) for x in (lo, mid, hi)]
    if not (gap - 0.02 <= lo and mid <= gap + 0.02 and hi <= gap + 0.04):
        fails.append("gap between the cut faces %.3f / %.3f / %.3f (5, 50, 95 %%), set %.2f" % (lo, mid, hi, gap))
    rims = [_rim(p) for p in res["parts"]]
    d = np.linalg.norm(rims[0][:, None] - rims[1][None], axis=2).min(1)
    info["rim_gap"] = [round(float(x), 3) for x in np.percentile(d, [5, 50, 95])]
    if not np.percentile(d, 95) < gap + 0.12:
        fails.append("the rims stand %.3f apart (95 %%), set %.2f" % (np.percentile(d, 95), gap))
    own = {tuple(x) for x in V.astype(np.float32).tolist()}
    kept = far = total = 0
    for p in res["parts"]:
        t = p["tris"][~p["cut"]]
        used = np.unique(t)
        kept += sum(tuple(x) in own for x in p["verts"][used].astype(np.float32).tolist())
        c = p["verts"][t].mean(1)
        far = max(far, max(ball.find_nearest(Vector(x))[3] for x in c[::5]))
        src = p["orig"][~p["cut"]]
        total += int((src < 0).sum())
        a = pln.tri_area(p["verts"], p["tris"][~p["cut"]])
        if a[L[src] != p["label"]].sum() > 0.02 * a.sum():
            fails.append("orig points at the other part's triangles")
    info["outside_off"] = round(far, 6)
    info["own_points_kept"] = round(kept / len(V), 4)
    if far > 1e-4 or kept < 0.97 * len(V) or total:
        fails.append("the outside changed: off by %.5f, %d of %d points kept, %d faces of no triangle"
                     % (far, kept, len(V), total))
    if abs(vol - (vol0 - area * gap)) > 0.002 * vol0:
        fails.append("volume: pieces %.0f, model %.0f less the gap %.0f" % (vol, vol0, area * gap))
    info["cut_off_plane"] = []
    for p in res["parts"]:
        c = p["verts"][p["tris"][p["cut"]]].mean(1)
        z = _tilt_off(c, tilt)
        z = z[np.linalg.norm(c - np.outer(c @ tilt, tilt), axis=1) < 17.0]
        info["cut_off_plane"].append(round(float(z.max() - z.min()), 3))
        if z.max() - z.min() > 0.6:
            fails.append("the cut face is not flat: %.2f from top to bottom" % (z.max() - z.min()))
        if not any(q["flat"] for q in p["caps"]):
            fails.append("no flat cut face to lay on the bed")
    for p, q in (res["parts"], res["parts"][::-1]):
        pts = p["verts"][::max(len(p["verts"]) // 400, 1)]
        n = int(_inside(_piece_tree(q), pts).sum())
        if n:
            fails.append("%d of %d points of one piece lie inside the other" % (n, len(pts)))
    r, v = cut("no gap", fit_gap=0.0)
    if abs(v - vol0) > 1e-4 * vol0:
        fails.append("no gap: volume %.2f of %.2f" % (v, vol0))
    r, v = cut("coarse grid", grid=100)
    if abs(v - vol) > 0.001 * vol0:
        fails.append("coarse grid: volume %.0f, fine %.0f" % (v, vol))
    return fails, info


def _case_solid_meshes():
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    V, T, L, tilt = _two_on_ball()
    c = V[T].mean(1)
    vol0 = abs(prg.signed_volume(V, T))
    base = dict(grid=150, fit_gap=0.2)

    def cut(tag, V_, T_, L_, want, vol, slack=0.012, closed=True):
        res = prg.split_seams(V_, T_, L_, base)
        v = sum(p["volume"] for p in res["parts"])
        info[tag] = [len(res["parts"]), round(v / vol, 4)]
        if len(res["parts"]) != want:
            fails.append("%s: %d pieces (want %d) %s" % (tag, len(res["parts"]), want, res["warnings"]))
        if closed and any(p["open_edges"] for p in res["parts"]):
            fails.append("%s: a piece is not closed" % tag)
        if not (1.0 - slack) * vol < v < 1.0005 * vol:
            fails.append("%s: the pieces hold %.0f of %.0f" % (tag, v, vol))
        return res

    def block(lo, hi, n=8):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=n - 1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        v = np.array([x.co[:] for x in bm.verts], dtype=np.float64)
        t = np.array([[x.index for x in f.verts] for f in bm.faces], dtype=np.int64)
        bm.free()
        return (v + 0.5) * (np.array(hi, dtype=float) - lo) + lo, t

    Vc, Tc = block([-15] * 3, [15] * 3, 16)
    cc = Vc[Tc].mean(1)
    r = cut("three_in_a_point", Vc, Tc, np.where(cc[:, 2] < 0, 0, np.where(cc[:, 0] < 0, 1, 2)), 3, 27000.0, 0.015)
    if len(r["seams"]) != 2 or any(s["connector"] != "NONE" for s in r["seams"]):
        fails.append("three in a point: cuts %s" % r["seams"])
    keep = ~((np.linalg.norm(c - [20, 0, 0], axis=1) < 3.0) | (np.linalg.norm(c - [0, 0, 20], axis=1) < 3.0))
    r = cut("two_holes", V, T[keep], L[keep], 2, vol0)
    if not any("hole" in w for w in r["warnings"]):
        fails.append("two holes: no word about them")
    cut("stl", V[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3), L, 2, vol0)
    cut("inside_out", V, T[:, ::-1], L, 2, vol0)
    T2 = T.copy()
    T2[::50] = T2[::50, ::-1]
    cut("some_turned_over", V, T2, L, 2, vol0)
    cut("doubled", V, np.vstack([T, T[:40]]), np.r_[L, L[:40]], 2, vol0)
    cut("hollow", np.vstack([V, 0.8 * V]), np.vstack([T, T[:, ::-1] + len(V)]), np.r_[L, L], 2,
        vol0 * (1 - 0.8 ** 3))
    A, TA = block([0, 0, 0], [20, 20, 20])
    for tag, at, want in (("shared_edge", 20, 4), ("shared_face", 0, 2)):
        B, TB = block([20, at, 0], [40, at + 20, 20])
        VV, TT = np.vstack([A, B]), np.vstack([TA, TB + len(A)])
        cut(tag, VV, TT, (VV[TT].mean(1)[:, 2] > 8).astype(np.int64), want, 16000.0, 0.015)
    e = T[0]
    cut("loose_fin", np.vstack([V, V[e[0]] * 1.2]), np.vstack([T, [e[0], e[1], len(V)]]), np.r_[L, L[0]], 2,
        vol0, closed=False)
    if bpy.data.scenes.get("vc_cut") or any(o.name.startswith("vc_cut") for o in bpy.data.objects) \
            or any(m.name.startswith(("vc_cut", "vc_turn")) for m in bpy.data.meshes):
        fails.append("the cut left its own scene, objects or meshes behind")
    half = (c[:, 2] > 0) & (c[:, 0] > 0)
    r = prg.split_seams(V, T[half], L[half], base)
    if r["parts"] and sum(p["volume"] for p in r["parts"]) > 0.6 * vol0:
        fails.append("an open quarter shell came out as a solid")
    return fails, info


def _case_solid_seams():
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    V, T = _ball_arrays(5, 20.0)
    c = V[T].mean(1)
    u = c / np.linalg.norm(c, axis=1)[:, None]
    turn = np.arctan2(c[:, 1], c[:, 0])
    gap = 0.2
    outline = [(0, -6), (12, -6), (12, -3), (16, -3), (16, 3), (12, 3), (12, 6), (0, 6)]
    pts = []
    for (r0, z0), (r1, z1) in zip(outline, outline[1:]):
        n = max(int(math.hypot(r1 - r0, z1 - z0) / 0.6), 1)
        pts += [(r0 + (r1 - r0) * k / n, z0 + (z1 - z0) * k / n) for k in range(n)]
    pts.append(outline[-1])
    bm = bmesh.new()
    vs = [bm.verts.new((x, 0, z)) for x, z in pts]
    es = [bm.edges.new(e) for e in zip(vs, vs[1:])]
    bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=128)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    Vw = np.array([x.co[:] for x in bm.verts], dtype=np.float64)
    Tw = np.array([[x.index for x in f.verts] for f in bm.faces], dtype=np.int64)
    bm.free()
    cw = Vw[Tw].mean(1)
    tyre = (np.hypot(cw[:, 0], cw[:, 1]) > 12.05) | ((np.abs(cw[:, 2]) < 2.9) & (np.hypot(cw[:, 0], cw[:, 1]) > 11.5))
    cases = [("patch", V, T, (u[:, 2] > 0.95).astype(np.int64), 2),
             ("wave", V, T, (c[:, 2] > 3.0 * np.sin(3 * turn)).astype(np.int64), 2),
             ("eight_in_a_point", V, T, (c[:, 0] > 0) + 2 * (c[:, 1] > 0) + 4 * (c[:, 2] > 0), 8),
             ("belt", V, T, np.digitize(c[:, 2], [-4.0, 4.0]), 3),
             ("tyre", Vw, Tw, tyre.astype(np.int64), 2)]
    for tag, V_, T_, L_, want in cases:
        vol0 = abs(prg.signed_volume(V_, T_))
        r0 = prg.split_seams(V_, T_, L_, dict(grid=200, fit_gap=0.0))
        res = prg.split_seams(V_, T_, L_, dict(grid=200, fit_gap=gap))
        P = res["parts"]
        share = sum(p["volume"] for p in r0["parts"]) / vol0
        face, _ = _solid_gaps(res)
        lo, mid, hi = (float(x) for x in np.percentile(face, [2, 50, 95])) if len(face) else (0, 0, 0)
        info[tag] = [len(P), round(share, 5)] + [round(x, 3) for x in (lo, mid, hi)]
        if len(P) != want or len(r0["parts"]) != want or res["joined"]:
            fails.append("%s: %d pieces (want %d) %s" % (tag, len(P), want, res["warnings"]))
        if any(p["open_edges"] for p in P + r0["parts"]):
            fails.append("%s: a piece is not closed" % tag)
        if abs(share - 1.0) > 1e-4:
            fails.append("%s: without a gap the pieces hold %.5f of the model" % (tag, share))
        if not (gap - 0.03 <= lo and abs(mid - gap) < 0.01 and hi <= gap + (0.09 if tag == "patch" else 0.05)):
            fails.append("%s: gap %.3f / %.3f / %.3f (2, 50, 95 %%), set %.2f" % (tag, lo, mid, hi, gap))
        trees = [_piece_tree(p) for p in P]
        n = _overlap(P, trees, 120)
        if n:
            fails.append("%s: %d points of a piece lie inside another piece" % (tag, n))
    return fails, info


def _shells(p):
    T = p["tris"]
    return len(np.unique(prg._components(len(p["verts"]), np.r_[T[:, 0], T[:, 1]],
                                         np.r_[T[:, 1], T[:, 2]])[T[:, 0]]))


def _shared(A, B, bench):
    V, T, _ = bench.change(A[0], A[1], np.zeros(len(A[1])), [('INTERSECT', B[0], B[1], 0)])
    return abs(prg.signed_volume(V, T)) if len(T) else 0.0


def _block(size=(40.0, 40.0, 50.0), wave=None, voxel=0.8):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1)))
    ob = _obj(bm, "block")
    ob.data.remesh_voxel_size = voxel
    ob.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    co, tri, _ = asp.tri_arrays(ob)
    bpy.data.objects.remove(ob)
    c = co[tri].mean(1)
    up = c[:, 2] > (0.0 if wave is None else wave(c[:, 0], c[:, 1]))
    return co.astype(float), tri.astype(np.int64), up.astype(np.int64)


def _two(p):
    return p["verts"], p["tris"]


def _case_joint_kinds():
    fails, info = [], {}
    V, T, L = _block()
    pj = asp.partjoint
    base = prg.split_seams(V, T, L, dict(fit_gap=0.15, connector="NONE", feet=True))
    if any("foot" in q for q in base["seams"]):
        fails.append("a flat cut got a flat base it does not need")
    bench = prg.Bench()
    try:
        for kind in pj.KINDS:
            prg.join_up(base, dict(connector=kind, feet=False, fallback=False, clearance=0.2))
            parts, loose = base["parts"], base["loose"]
            got = [q for q in base["seams"] if q["connector"] == kind]
            if len(got) != 1:
                fails.append("%s: not placed (%s)" % (kind, [q["skipped"] for q in base["seams"]]))
                continue
            solids = [_two(p) for p in parts] + [_two(q) for q in loose]
            if any(p["open_edges"] for p in parts + loose) or any(_shells(p) != 1 for p in parts + loose):
                fails.append("%s: open or in bits: %s" % (kind, [_shells(p) for p in parts + loose]))
            if len(loose) != (1 if kind in ("DOWEL", "HINGE") else 0):
                fails.append("%s: %d loose pins" % (kind, len(loose)))
            for i in range(len(solids)):
                for j in range(i):
                    v = _shared(solids[i], solids[j], bench)
                    if v > 1e-3:
                        fails.append("%s: solids %d and %d share %.3f mm3" % (kind, i, j, v))
            a = loose[0] if loose else next(p for p in parts if p["plug"].any() and p["volume"] == max(
                q["volume"] for q in parts))
            b = parts[0] if a is not parts[0] else parts[1]
            if kind != "MAGNET":
                sel = None if loose else a["plug"]
                P = a["verts"][a["tris"] if sel is None else a["tris"][sel]].mean(1)
                tree = _piece_tree(b, b["plug"])
                d = np.array([tree.find_nearest(Vector(x))[3] for x in P])
                info[kind] = [round(got[0]["size"], 1), round(float(np.percentile(d, 2)), 3)]
                if not 0.08 <= np.percentile(d, 2) <= 0.32:
                    fails.append("%s: plug to socket %.3f, set 0.2" % (kind, np.percentile(d, 2)))
        prg.join_up(base, dict(connector="MAGNET", feet=False, fallback=True, magnet_r=19.5))
        q = base["seams"][0]
        if q["connector"] != "PEG" or q.get("instead") != "too small":
            fails.append("no peg in place of a magnet that is too big: %s" % q["connector"])
    finally:
        bench.close()
    return fails, info


def _case_joint_hinge():
    fails, info = [], {}
    V, T, L = _block()
    base = prg.split_seams(V, T, L, dict(fit_gap=0.15))
    bench = prg.Bench()
    try:
        ways = {}
        for way in ("BOTH", "ONE", "OTHER"):
            prg.join_up(base, dict(connector="HINGE", hinge_way=way, hinge_bend=60.0, clearance=0.2))
            q = base["seams"][0]
            if q["connector"] != "HINGE":
                return ["no hinge: %s" % q["skipped"]], {}
            pin = base["loose"][0]
            axis, mid = Vector(pin["axis"]), Vector(pin["verts"].mean(0))
            fixed = next(p for i, p in enumerate(base["parts"]) if i == q["plug"])
            turns = next(p for i, p in enumerate(base["parts"]) if i != q["plug"])
            hit = {}
            for deg in (-58, -30, 30, 58):
                R = np.array(Matrix.Rotation(math.radians(deg), 3, axis))
                W = (turns["verts"] - np.array(mid)) @ R.T + np.array(mid)
                hit[deg] = _shared(_two(fixed), (W, turns["tris"]), bench)
            info[way] = {k: round(v, 3) for k, v in hit.items()}
            ways[way] = (max(hit[-58], hit[-30]) < 0.01, max(hit[58], hit[30]) < 0.01)
            for far in (3.0, 12.0, 30.0):
                W = pin["verts"] + np.array(axis) * far
                v = max(_shared(_two(p), (W, pin["tris"]), bench) for p in base["parts"])
                if v > 1e-3:
                    fails.append("%s: the pin is stuck after %.0f mm (%.2f mm3)" % (way, far, v))
        if ways["BOTH"] != (True, True) or sorted(ways["ONE"]) != [False, True] or \
                ways["OTHER"] != ways["ONE"][::-1]:
            fails.append("it does not bend the way it says (free back, forward): %s" % ways)
    finally:
        bench.close()
    return fails, info


def _case_flat_base():
    fails, info = [], {}
    wave = lambda x, y: 6.0 + 2.5 * np.sin(x / 5.0) + 2.0 * np.cos(y / 7.0)
    V, T, L = _block(wave=wave)
    res = prg.split_seams(V, T, L, dict(fit_gap=0.2))
    bare = res["parts"]
    k = int(np.argmin([p["volume"] for p in bare]))
    flat0 = max([c["area"] for c in bare[k]["caps"] if c["flat"]], default=0.0)
    bench = prg.Bench()
    try:
        for kind in ("NONE", "MAGNET", "DOWEL"):
            prg.join_up(res, dict(connector=kind, feet=True, magnet_r=3.0, magnet_h=2.0))
            q = res["seams"][0]
            A, B = res["parts"][k], res["parts"][1 - k]
            if "foot" not in q or q["connector"] != ("FOOT" if kind == "NONE" else kind):
                fails.append("%s: %s, foot %s" % (kind, q["connector"], "foot" in q))
                continue
            if A["open_edges"] or B["open_edges"] or _shells(A) != 1 or _shells(B) != 1:
                fails.append("%s: a piece is open or in bits" % kind)
            caps = [c for c in A["caps"] if c["flat"] and not c["peg"]]
            best = max(caps, key=lambda c: c["area"])
            n = np.asarray(best["normal"])
            info[kind] = [round(flat0), round(best["area"])]
            if best["area"] < 0.6 * 1600 - (60 if kind != "NONE" else 0):
                fails.append("%s: flat base only %.0f mm2" % (kind, best["area"]))
            h = A["verts"] @ n
            if h.max() - float(np.asarray(best["centre"]) @ n) > 0.01:
                fails.append("%s: the piece reaches %.2f past its flat base" % (
                    kind, h.max() - float(np.asarray(best["centre"]) @ n)))
            for far in (0.0, 1.0, 4.0):
                v = _shared((A["verts"] - n * far, A["tris"]), _two(B), bench)
                if v > 1e-3:
                    fails.append("%s: lifted by %.0f the pieces share %.3f mm3" % (kind, far, v))
        out = [float(pln.tri_area(p["verts"], p["tris"][~p["cut"]]).sum()) for p in (bare[k], res["parts"][k])]
        if abs(out[0] - out[1]) > 1e-3 * out[0]:
            fails.append("the outside changed: %.1f -> %.1f mm2" % tuple(out))
        prg.join_up(res, dict(connector="NONE", feet=True))
        d = _face_gaps(res["parts"])
        lo, mid = np.percentile(d[0], [2, 50])
        info["gap"] = [round(float(lo), 3), round(float(mid), 3)]
        if lo < 0.15 or abs(mid - 0.2) > 0.02:
            fails.append("gap %.3f / %.3f, set 0.2" % (lo, mid))
        prg.join_up(res, dict(connector="BALL", feet=True))
        q = res["seams"][0]
        if "foot" in q or q["connector"] != "BALL" or not q["stuck"]:
            fails.append("ball joint on a wavy seam: %s stuck=%s" % (q["connector"], q.get("stuck")))
    finally:
        bench.close()
    return fails, info


def _case_joint_change():
    fails, info = [], {}
    S = bpy.context.scene
    ob, _ = _scan_figure()
    asp.apply_count(ob, 5)
    made, text = _cut(ob, 'PEG', method='SOLID', fit_gap=0.15)
    res = asp.LAST["res"]
    seams = [(q["a"], q["b"]) for q in res["seams"] if q["connector"] == "PEG"]
    if len(seams) != 4:
        fails.append("%d pegs: %s" % (len(seams), text))
    keep = [id(p) for p in res["parts"]]
    names = {o["vc_part_no"]: o.name for o in made if "vc_part_no" in o}
    q = seams[-1]
    for kind, word, pins in (("DOWEL", "loose pin", 1), ("BALL", "ball joint", 0), ("NONE", "no joint", 0),
                             ("PEG", "peg", 0)):
        made, text = asp.change_joints(S, {q}, kind)
        res = asp.LAST["res"]
        got = {o["vc_part_no"]: o.name for o in made if "vc_part_no" in o}
        n_pin = sum(1 for o in made if o.get("vc_pin"))
        info[kind] = text
        if word not in text or got != names or n_pin != pins or len(got) != 5:
            fails.append("%s: '%s', %d pins, names kept %s" % (kind, text, n_pin, got == names))
        same = [id(p) == i for p, i in zip(res["parts"], keep)]
        if sum(same) < 3:
            fails.append("%s: pieces that have nothing to do with it were made again" % kind)
        if any(p["open_edges"] or _shells(p) != 1 for p in res["parts"]):
            fails.append("%s: a piece is open or in bits" % kind)
    was = next(s for s in res["seams"] if (s["a"], s["b"]) == q)["plug"]
    asp.change_joints(S, {q}, "PEG", None, True)
    now = next(s for s in asp.LAST["res"]["seams"] if (s["a"], s["b"]) == q)["plug"]
    if was == now:
        fails.append("Swap Sides left the peg on the same piece")
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in asp.pieces_collection(ob.name).objects:
        if o.get("vc_part_no") in q:
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
    if not hasattr(bpy.types, "VIBECUT_OT_as_joint"):
        bpy.utils.register_class(asp.VIBECUT_OT_as_joint)
    if not asp.can_change(bpy.context) or bpy.ops.vibecut.as_joint(kind='BALL') != {'FINISHED'}:
        fails.append("the Change Joint button did not run")
    elif next(s for s in asp.LAST["res"]["seams"] if (s["a"], s["b"]) == q)["connector"] != "BALL":
        fails.append("the Change Joint button made no ball joint")
    return fails, info


def _case_test_strip():
    fails, info = [], {}
    pj = asp.partjoint
    S = bpy.context.scene
    o = dict(pj.DEFAULTS)
    gaps = [0.10, 0.15, 0.20, 0.25, 0.30]
    bench = prg.Bench()
    try:
        for kind in pj.KINDS:
            for size in (6.0, 10.0):
                got = pj.test_strip(kind, o, size, gaps)
                if not got:
                    if size > 6.0 or kind not in ("HINGE", "CLIP", "CLICK"):
                        fails.append("%s %.0f: no strip" % (kind, size))
                    continue
                done = {n: bench.make(q) for n, q in got}
                want = dict(MAGNET=1, DOWEL=2, HINGE=15).get(kind, 2)
                if len(done) != want:
                    fails.append("%s %.0f: %d solids (want %d)" % (kind, size, len(done), want))
                for n, (V, T) in done.items():
                    if prg.open_edges(T, len(V)) or prg.signed_volume(V, T) <= 0 or abs(V[:, 2].min()) > 1e-3:
                        fails.append("%s %.0f %s: open or not on the bed (%.3f)" % (kind, size, n, V[:, 2].min()))
                    if _shells(dict(verts=V, tris=T)) != 1:
                        fails.append("%s %.0f %s: %d bits" % (kind, size, n, _shells(dict(verts=V, tris=T))))
                names = list(done)
                for i in range(len(names)):
                    for j in range(i):
                        if _shared(done[names[i]], done[names[j]], bench) > 1e-3:
                            fails.append("%s %.0f: %s stands in %s" % (kind, size, names[i], names[j]))
                P = np.concatenate([V for V, _ in done.values()])
                info["%s %.0f" % (kind, size)] = [round(float(x)) for x in np.ptp(P, axis=0)]
    finally:
        bench.close()
    S.vibecut_as_method, S.vibecut_as_connector, S.vibecut_as_strip_size = 'SOLID', 'BALL', 6.0
    made, text = asp.make_strip(bpy.context)
    if len(made) != 2 or "ball joint" not in text:
        fails.append("panel: %d parts, %s" % (len(made), text))
    S.vibecut_as_connector = 'PEG'
    return fails, info


def _case_solid_figure():
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    S = bpy.context.scene
    ob, _ = _scan_figure()
    vol0 = _volume(ob)
    asp.apply_count(ob, 5)
    made, text = _cut(ob, 'PEG', method='SOLID', fit_gap=0.15, relief=0.2)
    pieces = [o for o in made if not o.get("vc_pin")]
    info["text"] = text.splitlines()[0]
    if len(pieces) != 5 or any(o.get("vc_open_edges", 0) for o in pieces):
        fails.append("%d pieces: %s" % (len(pieces), text))
    if "4 pegs" not in text or "Clean Cut" not in text or "watertight" not in text:
        fails.append("status: %s" % text)
    vols = [_volume(o) for o in pieces]
    info["volume"] = round(sum(vols) / vol0, 4)
    if not (0.97 * vol0 < sum(vols) <= 1.001 * vol0):
        fails.append("volume %.0f -> %.0f" % (vol0, sum(vols)))
    res = asp.LAST["res"]
    if res.get("method") != 'SOLID' or res["pins"] or any(_shells(p) != 1 for p in res["parts"]):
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
    if wrong > 0.025 * total:
        fails.append("%.1f %% of the pieces' outside lies on another part" % (100.0 * wrong / total))
    trees = [_piece_tree(p) for p in res["parts"]]
    hits = _overlap(res["parts"], trees, 150)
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
    fm = bpy.data.meshes.new("fin")
    inv = pieces[0].matrix_world.inverted()
    c0 = np.array(pieces[0].matrix_world.translation)
    fm.from_pydata([inv @ Vector((c0[0] + 60 + x, c0[1] + y, z)) for x, y, z in
                    ((0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 9))], [], [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])
    fin = bpy.data.objects.new("fin", fm)
    fin["vc_fins_of"] = pieces[0].name
    S.collection.objects.link(fin)
    fin.parent = pieces[0]
    if asp.source_of(fin) is not ob:
        fails.append("a click on a fin does not mean its model")
    out2 = asp.export_pieces(S, ob.name, folder, True)
    more = [b["tris"] - a["tris"] for a, b in zip(out, out2)]
    if sorted(more) != [0, 0, 0, 0, 4] or len(out2) != 5:
        fails.append("the fin is not in the file of its piece: %s" % more)
    for r in out2:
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
    vol0 = abs(prg.signed_volume(co, tri))
    r = prg.split_seams(co, tri, L, dict(grid=200, fit_gap=0.15))
    labels = sorted(p["label"] for p in r["parts"])
    if labels != [0, 1, 2] or any(p["open_edges"] for p in r["parts"]):
        fails.append("ball / ring / block: pieces %s" % labels)
    else:
        trees = [_piece_tree(p) for p in r["parts"]]
        hits = _overlap(r["parts"], trees, 1000)
        g = _solid_gaps(r)[0]
        info["grip_gap"] = [round(float(x), 3) for x in np.percentile(g, [2, 50, 95])]
        if np.percentile(g, 2) < 0.1 or abs(np.median(g) - 0.15) > 0.01:
            fails.append("ball / ring / block: gap %s (set 0.15)" % info["grip_gap"])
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
        rim = _rim(pb)
        mid = pb["verts"][pb["tris"]].mean(1)
        well = np.zeros(len(mid), dtype=bool)
        ci = np.flatnonzero(pb["cut"])
        well[ci] = [np.linalg.norm(rim - q, axis=1).min() > 1.0 for q in mid[ci]]
        both &= well[adj[:, 0]] & well[adj[:, 1]]
        turn = np.degrees(np.arccos(np.clip((nrm[adj[both, 0]] * nrm[adj[both, 1]]).sum(1), -1, 1)))
        info["grip_cut_turn_deg"] = [round(float(x), 1) for x in np.percentile(turn, [50, 99])]
        if np.percentile(turn, 99) > 40.0:
            fails.append("ball / ring / block: the ball's cut face is rough (99 %% of the turns "
                         "between its triangles under %.0f degrees)" % np.percentile(turn, 99))
    return fails, info


def _case_no_crumbs():
    fails, info = [], {}
    S = bpy.context.scene

    def build(bm):
        for c, r in (((0, 0, 30), 14.0), ((0, 0, 52), 10.0), ((0, -10.0, 54), 1.5), ((13, 0, 34), 1.6)):
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=r, matrix=Matrix.Translation(c))

    ob = _skin(build, "warts", 0.35)
    ob.data.shade_flat()
    ob.data.transform(Matrix.Scale(10.0, 4))
    ob.location = (30.0, 0.0, 5.0)
    bpy.context.view_layer.update()
    low = min((ob.matrix_world @ v.co).z for v in ob.data.vertices)
    if not asp.size_problem(asp.model_size(ob, S)):
        fails.append("no word about a model of %.0f mm" % max(asp.model_size(ob, S)))
    asp.set_size(ob, S, 60.0)
    size = asp.model_size(ob, S)
    if abs(max(size) - 60.0) > 0.01 or asp.size_problem(size):
        fails.append("Set Print Size: %s" % size)
    if abs(min((ob.matrix_world @ v.co).z for v in ob.data.vertices) - low) > 0.01:
        fails.append("the model no longer stands where it stood")

    co, tri, tp = asp.tri_arrays(ob)
    asp.scan_blocking(ob)
    S.vibecut_as_least = 0.0
    n0, joined = asp.show_parts(ob, S, 4)
    if (n0, joined) != (4, 0):
        fails.append("Smallest Part 0: %d parts, %d joined (want 4, 0)" % (n0, joined))
    S.vibecut_as_least = 5.0
    if asp.small_parts(ob, S) != 0 and asp.n_parts(ob) == 4:
        fails.append("changing Smallest Part did not start over")
    n, joined = asp.show_parts(ob, S, 4)
    info["parts"] = [n0, n, joined]
    if (n, joined) != (2, 2) or asp.small_parts(ob, S):
        fails.append("Smallest Part 5 mm: %d parts, %d joined (want 2, 2)" % (n, joined))
    if "2 tiny spots" not in asp.parts_text(S, n, joined):
        fails.append("nobody is told: %s" % asp.parts_text(S, n, joined))

    V0 = np.array([v.co[:] for v in ob.data.vertices])
    S.vibecut_as_peek = 1.0
    peek = bpy.data.objects.get(asp.PEEK)
    if peek is None or not ob.hide_get():
        fails.append("Peek Apart shows nothing")
    else:
        if len(peek.data.polygons) != len(tri) or peek.dimensions.z < ob.dimensions.z * 1.2:
            fails.append("Peek Apart: %d of %d triangles, %.0f mm tall" % (
                len(peek.data.polygons), len(tri), peek.dimensions.z))
        bpy.context.view_layer.objects.active = peek
        if asp._target(bpy.context) != ob:
            fails.append("with the peek in view the panel lost the model")
    asp.drop_peek(S)
    if bpy.data.objects.get(asp.PEEK) or ob.hide_get() or S.vibecut_as_peek:
        fails.append("the peek is not put away")
    if np.abs(np.array([v.co[:] for v in ob.data.vertices]) - V0).max() > 0:
        fails.append("the peek changed the model")
    bpy.context.view_layer.objects.active = ob

    if prg.available():
        asp.apply_count(ob, 4)
        made, text = _cut(ob, 'NONE', method='SOLID', fit_gap=0.15, feet=False)
        res = asp.LAST["res"]
        info["pieces"] = len(res["parts"])
        if len(res["parts"]) != 2 or not any("under 5 mm" in w for w in res["warnings"]):
            fails.append("the cut made %d pieces: %s" % (len(res["parts"]), res["warnings"]))
        words = asp.short_text(S, res)
        if not words.startswith("2 pieces, all closed") or len(words.splitlines()) > 4:
            fails.append("short text: %s" % words)
        job, why = asp.cut_inputs(bpy.context, ob)
        half = (res["tri_label"] == res["parts"][0]["label"]) & (co[tri].mean(1)[:, 0] > co[:, 0].mean())
        res["tri_label"] = np.where(half, 3, res["tri_label"])
        res.pop("label_area", None)
        made, _ = asp.cut_finish(bpy.context, ob, job, res)
        if "more than one colour" not in asp.short_text(S, res):
            fails.append("nobody is told about the piece with two colours")
        cols = {o.name: o.get("vc_colours") for o in made}
        info["colours"] = sorted(cols.values())
        for o in made:
            used = np.zeros(len(o.data.polygons), dtype=np.int32)
            o.data.polygons.foreach_get("material_index", used)
            if len(np.unique(used)) != len(o.data.materials) or len(o.data.materials) != o["vc_colours"]:
                fails.append("%s: %d colours, %d materials, %d used" % (
                    o.name, o["vc_colours"], len(o.data.materials), len(np.unique(used))))
        if any(o.get("vc_open_edges", 1) for o in made):
            fails.append("open pieces")
        if any(q.use_smooth for q in ob.data.polygons) or any(q.use_smooth for o in made for q in o.data.polygons):
            fails.append("the flat shaded model came out smooth")
        if sorted(cols.values()) != [1, 2]:
            fails.append("colours per piece: %s" % cols)
        run = asp.CutJob(job)
        run.finish()
        if run.result is None or prg.RELAY is not None:
            fails.append("cut in the background: %s" % run.error)
        else:
            a = sorted(p["volume"] for p in res["parts"])
            b = sorted(p["volume"] for p in run.result["parts"])
            if len(a) != len(b) or np.abs(np.array(a) - b).max() > 1e-3 * max(a):
                fails.append("cut in the background gives other pieces: %s / %s" % (a, b))
        run = asp.CutJob(job)
        run.stop = True
        run.finish()
        if run.result is not None or "Stopped" not in (run.error or ""):
            fails.append("Esc: %s" % run.error)
    S.vibecut_as_feet = True
    S.vibecut_as_least = 5.0
    return fails, info


def _case_solid_crumb():
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    ob = _skin(lambda bm: [bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=r,
                                                     matrix=Matrix.Translation(c))
                           for c, r in (((0, 0, 0), 12.0), ((0, 0, 14.0), 2.6))], "knob", 0.3)
    V, T, _ = asp.tri_arrays(ob)
    L = (V[T].mean(1)[:, 2] > 11.9).astype(np.int64)
    old = prg.Cutter.crumb
    o = dict(connector='NONE', fit_gap=0.15, feet=False)
    for tag, least, rule, want in (("off", 0.0, True, 2), ("no_rule", 6.0, False, 2), ("on", 6.0, True, 1),
                                   ("smaller", 3.0, True, 2)):
        if not rule:
            prg.Cutter.crumb = lambda *a, **k: False
            pt = prg._sibling("parttidy")
            keep, pt.join_small = pt.join_small, lambda surf, part, *a: (part, 0, 0)
        elif tag == "on":
            pt = prg._sibling("parttidy")
            keep, pt.join_small = pt.join_small, lambda surf, part, *a: (part, 0, 0)
        try:
            res = prg.split_seams(V, T, L, dict(o, least=least))
        finally:
            prg.Cutter.crumb = old
            if tag in ("no_rule", "on"):
                pt.join_small = keep
        info[tag] = len(res["parts"])
        if len(res["parts"]) != want or any(p["open_edges"] for p in res["parts"]):
            fails.append("%s: %d pieces (want %d) %s" % (tag, len(res["parts"]), want, res["warnings"]))
        if tag == "on" and "stayed together" not in " ".join(res["warnings"]):
            fails.append("not told: %s" % res["warnings"])
    return fails, info


def _case_stuck_bodies():
    fails, info = [], {}
    if not prg.available():
        return ["this Blender has no OpenVDB for Python"], {}
    V1, T1 = _block_arrays((-15, -15, 0), (15, 15, 20))
    V2, T2 = _block_arrays((-3, -3, 12), (3, 3, 45))
    V3, T3 = _block_arrays((40, 0, 0), (41, 1, 1))
    V = np.vstack([V1, V2, V3])
    T = np.vstack([T1, T2 + len(V1), T3 + len(V1) + len(V2)])
    L = np.r_[np.zeros(len(T1), int), np.ones(len(T2), int), np.full(len(T3), 2)]
    res = prg.split_seams(V, T, L, dict(connector='NONE', fit_gap=0.2, least=5.0, feet=False))
    P = res["parts"]
    vol = sum(p["volume"] for p in P)
    info["pieces"], info["volume"] = len(P), round(vol, 1)
    want = 30 * 30 * 20 + 6 * 6 * 25.0
    if len(P) != 2 or any(p["open_edges"] for p in P):
        fails.append("%d pieces %s" % (len(P), res["warnings"]))
    if not 0.985 * want < vol < want:
        fails.append("volume %.0f (want just under %.0f)" % (vol, want))
    hits = _overlap(P, [_piece_tree(p) for p in P], 400)
    if hits:
        fails.append("%d points of a piece lie inside the other" % hits)
    words = " ".join(res["warnings"])
    if "stuck" not in words or "crumb" not in words:
        fails.append("not told: %s" % words)
    return fails, info


def _block_arrays(lo, hi, n=8):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=n, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    lo, hi = np.array(lo, float), np.array(hi, float)
    V = (np.array([v.co[:] for v in bm.verts]) + 0.5) * (hi - lo) + lo
    T = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    return V, T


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
    ("split_line", _case_line),
    ("split_solid_fit", _case_solid_fit),
    ("split_solid_seams", _case_solid_seams),
    ("split_solid_meshes", _case_solid_meshes),
    ("split_solid_figure", _case_solid_figure),
    ("split_joint_kinds", _case_joint_kinds),
    ("split_joint_hinge", _case_joint_hinge),
    ("split_flat_base", _case_flat_base),
    ("split_joint_change", _case_joint_change),
    ("split_test_strip", _case_test_strip),
    ("split_no_crumbs", _case_no_crumbs),
    ("split_stuck_bodies", _case_stuck_bodies),
    ("split_solid_crumb", _case_solid_crumb),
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
