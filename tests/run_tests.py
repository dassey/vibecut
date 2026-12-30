import importlib.util
import json
import math
import os
import sys
import time
import traceback

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "vibecut")
OUT_DIR = os.path.join(HERE, "output")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fsw = _load("vibecut_supports_test", os.path.join(PKG, "supports.py"))
mt = _load("vibecut_meshtools_test", os.path.join(PKG, "mesh_tools.py"))
det = _load("vibecut_detection_test", os.path.join(PKG, "detection.py"))
tl = _load("vibecut_tools_test", os.path.join(PKG, "tools.py"))
cc = _load("vibecut_click_collapse_test",
           os.path.join(PKG, "click_collapse.py"))
hg = _load("vibecut_hinge_test", os.path.join(PKG, "hinge.py"))
ms = _load("vibecut_measure_test", os.path.join(PKG, "measure.py"))


def wipe_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    bpy.context.view_layer.update()


def obj_from_bm(bm, name):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    return ob


def add_box(bm, cx, cy, z0, z1, sx, sy):
    mat = (Matrix.Translation(Vector((cx, cy, (z0 + z1) / 2)))
           @ Matrix.Diagonal(Vector((sx, sy, z1 - z0, 1.0))))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def boolean_diff(name, build_base, build_cutter):
    bm = bmesh.new()
    build_base(bm)
    base = obj_from_bm(bm, name + "_base")
    bm = bmesh.new()
    build_cutter(bm)
    cutter = obj_from_bm(bm, name + "_cutter")
    mod = base.modifiers.new("diff", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.solver = 'EXACT'
    mod.object = cutter
    fsw._apply_modifiers_inplace(base)
    fsw._remove_object(cutter)
    base.name = name
    bpy.context.view_layer.update()
    return base


def make_table():
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 20, 8, 8)
    add_box(bm, 0, 0, 20, 24, 40, 40)
    return obj_from_bm(bm, "table")


def make_thin_fin():
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 38, 4, 4)
    add_box(bm, 0, 12.0, 35, 38, 4, 22)
    return obj_from_bm(bm, "thin_fin")


def make_suzanne():
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm, matrix=Matrix.Scale(15.0, 4))
    return obj_from_bm(bm, "suzanne")


def make_bridge(span, name):
    half = span / 2 + 4
    bm = bmesh.new()
    add_box(bm, -half, 0, 0, 22, 8, 8)
    add_box(bm, half, 0, 0, 22, 8, 8)
    add_box(bm, 0, 0, 22, 26, 2 * half + 8, 8)
    return obj_from_bm(bm, name)


def make_cavity_sealed():
    def base(bm):
        add_box(bm, 0, 0, 0, 30, 30, 30)

    def cutter(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16,
                                  radius=8.0,
                                  matrix=Matrix.Translation((0, 0, 15)))
    return boolean_diff("cavity_sealed", base, cutter)


def make_cavity_tunnel():
    def base(bm):
        add_box(bm, 0, 0, 0, 30, 30, 30)

    def cutter(bm):
        mat = (Matrix.Translation((0, 0, 15))
               @ Matrix.Rotation(math.radians(90.0), 4, 'X'))
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=32,
                              radius1=7.0, radius2=7.0, depth=40.0,
                              matrix=mat)
    return boolean_diff("cavity_tunnel", base, cutter)


def make_sphere():
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=20.0,
                              matrix=Matrix.Translation((0, 0, 20)))
    return obj_from_bm(bm, "sphere")


def check_case(name, rep, expect):
    fails = []
    v = rep["validation"]
    strategies = set(k for k, c in rep["strategies"].items() if c > 0)

    if expect.get("all_pass", True) and not v.get("all_pass", False):
        failing = [k for k, d in v.items()
                   if isinstance(d, dict) and not d.get("pass", True)]
        fails.append("validation failed: %s" % failing)

    for s in expect.get("must_have", []):
        if s not in strategies:
            fails.append("expected strategy %s, got %s"
                         % (s, sorted(strategies)))
    if expect.get("any_of") and not (strategies & set(expect["any_of"])):
        fails.append("expected one of %s, got %s"
                     % (expect["any_of"], sorted(strategies)))

    if expect.get("support_object") is True and not rep["support_object"]:
        fails.append("expected support geometry, got none")
    if expect.get("support_object") is False and rep["support_object"]:
        fails.append("expected NO support geometry, got %s"
                     % rep["support_object"])

    if expect.get("bridges") is True and not rep["bridges_mm"]:
        fails.append("expected bridge detection")
    if expect.get("warn_contains"):
        blob = " ".join(rep["warnings"]).lower()
        if expect["warn_contains"].lower() not in blob:
            fails.append("expected warning containing %r"
                         % expect["warn_contains"])

    cov = v.get("coverage", {})
    if cov.get("needed", 0) > 0 and cov.get("fraction", 1.0) < 0.92:
        fails.append("coverage %.2f below 0.92" % cov.get("fraction", 0))

    return (not fails), fails


SUPPORT_CASES = [
    ("table", make_table,
     {"must_have": ["PILLAR"], "support_object": True}),
    ("thin_fin", make_thin_fin,
     {"any_of": ["PILLAR", "TREE"], "support_object": True}),
    ("suzanne", make_suzanne,
     {"must_have": ["TREE"], "support_object": True}),
    ("bridge_ok", lambda: make_bridge(8.0, "bridge_ok"),
     {"must_have": ["BRIDGE"], "support_object": False, "bridges": True}),
    ("bridge_long", lambda: make_bridge(20.0, "bridge_long"),
     {"any_of": ["PILLAR", "TREE"], "support_object": True}),
    ("cavity_sealed", make_cavity_sealed,
     {"must_have": ["SEALED"], "support_object": False,
      "warn_contains": "sealed"}),
    ("cavity_tunnel", make_cavity_tunnel,
     {"any_of": ["CAVITY", "TREE"], "support_object": True}),
    ("sphere", make_sphere,
     {"must_have": ["CRADLE"], "support_object": True}),
]


def run_support_cases(results):
    for name, builder, expect in SUPPORT_CASES:
        wipe_scene()
        t0 = time.time()
        entry = {"case": name}
        try:
            ob = builder()
            P = fsw.Params()
            P.style = "SOLID"
            rep = fsw.run_pipeline(ob, P,
                                   collection=bpy.context.scene.collection)
            ok, fails = check_case(name, rep, expect)
            entry.update({
                "ok": ok,
                "failures": fails,
                "strategies": rep["strategies"],
                "islands": rep["islands"],
                "bridges_mm": rep["bridges_mm"],
                "support_object": rep["support_object"],
                "attempts": rep["attempts"],
                "validation": {
                    k: ({kk: vv for kk, vv in d.items()}
                        if isinstance(d, dict) else d)
                    for k, d in rep["validation"].items()},
                "island_notes": [d for d in rep["island_detail"]
                                 if d.get("note")],
                "warnings": rep["warnings"],
                "seconds": round(time.time() - t0, 1),
            })
            try:
                sup = (bpy.data.objects.get(rep["support_object"])
                       if rep["support_object"] else None)
                fsw.export_stls(ob, sup, OUT_DIR)
            except Exception as e:
                entry["stl_export_error"] = str(e)
            if name == "suzanne":
                fsw.write_profile_files(rep, OUT_DIR)
        except Exception as e:
            entry.update({"ok": False,
                          "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-2500:],
                          "seconds": round(time.time() - t0, 1)})
        results.append(entry)
        print("CASE_RESULT " + json.dumps(entry))
        sys.stdout.flush()


def run_flatten_case(results):
    wipe_scene()
    entry = {"case": "flatten_native"}
    try:
        import random as _r
        rng = _r.Random(7)
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=12, y_segments=12, size=20.0)
        tilt = (Matrix.Rotation(math.radians(25), 4, 'X')
                @ Matrix.Rotation(math.radians(15), 4, 'Y'))
        for v in bm.verts:
            v.co = tilt @ v.co
        normal = (tilt @ Vector((0, 0, 1))).normalized()
        for v in bm.verts:
            v.co += normal * rng.uniform(-1.2, 1.2)

        verts = list(bm.verts)
        co, no = mt._best_fit_plane([v.co for v in verts])
        mt._flatten_with_influence(verts, co, no, 1.0)

        worst = max(abs((v.co - co).dot(no)) for v in verts)
        align = abs(no.dot(normal))
        bm.free()
        entry.update({
            "ok": worst < 1e-5 and align > 0.99,
            "failures": [] if (worst < 1e-5 and align > 0.99) else
                        ["worst dev %.6f, plane alignment %.4f"
                         % (worst, align)],
            "worst_deviation_mm": round(worst, 6),
            "plane_alignment": round(align, 4),
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_line_shape_cases(results):
    import random as _r
    rng = _r.Random(2)

    def chain(pts):
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in pts]
        for a, b in zip(vs, vs[1:]):
            bm.edges.new((a, b))
        return bm, vs

    entry = {"case": "straighten_to_axis"}
    try:
        bm, vs = chain([(i, 5 + rng.uniform(-.2, .2), 3 + rng.uniform(-.2, .2))
                        for i in range(12)])
        mw = Matrix.Translation((2, 0, 1))
        xs = [(mw @ v.co).x for v in vs]
        idx = mt._straighten_component_to_axis(vs, mw, mw.inverted())
        w = [mw @ v.co for v in vs]
        dev = max(max(abs(c.y - w[0].y), abs(c.z - w[0].z)) for c in w)
        dx = max(abs(c.x - x) for c, x in zip(w, xs))
        bm.free()
        bm2, vs2 = chain([(i, 5 + rng.uniform(-.2, .2), 3 + rng.uniform(-.2, .2))
                          for i in range(12)])
        zs = [v.co.z for v in vs2]
        mt._straighten_component_to_axis(vs2, Matrix(), Matrix(),
                                         (True, True, False))
        z_drift = max(abs(v.co.z - z) for v, z in zip(vs2, zs))
        y_dev = max(abs(v.co.y - vs2[0].co.y) for v in vs2)
        bm2.free()
        ok = (idx == 0 and dev < 1e-6 and dx < 1e-6
              and z_drift < 1e-6 and y_dev < 1e-6)
        entry.update({"ok": ok, "axis": idx, "yz_dev": dev, "x_drift": dx,
                      "zlock_z_drift": z_drift, "zlock_y_dev": y_dev,
                      "failures": [] if ok else
                      ["axis %d yz dev %.6f x drift %.6f zlock z %.6f y %.6f"
                       % (idx, dev, dx, z_drift, y_dev)]})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))

    entry = {"case": "curve_line"}
    try:
        def truth(x):
            return 2 * math.sin(x / 3)
        pts = []
        for i in range(400):
            x = -10 + 20 * i / 399
            pts.append((x, truth(x) + rng.uniform(-.05, .05)
                        + (1.0 if i % 80 == 40 else 0.0), 0.0))
        bm, vs = chain(pts)
        ends = (vs[0].co.copy(), vs[-1].co.copy())
        moved = mt._curve_component(list(reversed(vs)))
        worst = max(abs(v.co.y - truth(v.co.x)) for v in vs)
        pinned = (vs[0].co - ends[0]).length + (vs[-1].co - ends[1]).length
        bm.free()
        ok = moved and worst < 0.08 and pinned < 1e-6
        entry.update({"ok": ok, "worst_err": round(worst, 4),
                      "failures": [] if ok else
                      ["worst %.4f pinned drift %.6f" % (worst, pinned)]})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_bevel_case(results):
    wipe_scene()
    entry = {"case": "auto_bevel"}
    try:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=20.0)
        n_faces_before = len(bm.faces)
        edges = list(bm.edges)
        bmesh.ops.bevel(bm, geom=edges, offset=0.4, offset_type='OFFSET',
                        segments=2, profile=0.5, affect='EDGES',
                        clamp_overlap=True, loop_slide=True)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        n_faces_after = len(bm.faces)
        worst_angle = 0.0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                try:
                    worst_angle = max(worst_angle,
                                      math.degrees(e.calc_face_angle()))
                except ValueError:
                    pass
        bm.free()
        ok = (non_manifold == 0 and n_faces_after > n_faces_before
              and worst_angle < 89.0)
        entry.update({
            "ok": ok,
            "failures": [] if ok else
                        ["non_manifold=%d faces %d->%d worst_angle=%.1f"
                         % (non_manifold, n_faces_before, n_faces_after,
                            worst_angle)],
            "faces_before": n_faces_before,
            "faces_after": n_faces_after,
            "sharpest_remaining_deg": round(worst_angle, 1),
        })

        bm2 = bmesh.new()
        bmesh.ops.create_cube(bm2, size=20.0)
        ob = obj_from_bm(bm2, "bevel_mod_test")
        mod = ob.modifiers.new("VibeCut Bevel", 'BEVEL')
        mod.width = 0.4
        mod.segments = 2
        mod.limit_method = 'ANGLE'
        mod.angle_limit = math.radians(30.0)
        mod.miter_outer = 'MITER_ARC'
        mod.use_clamp_overlap = True
        me = fsw._evaluated_mesh_of(ob)
        entry["modifier_eval_faces"] = len(me.polygons)
        if len(me.polygons) <= 6:
            entry["ok"] = False
            entry["failures"].append("bevel modifier produced no new faces")
        bpy.data.meshes.remove(me)
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def _add_capsule(bm, p1, p2, r, segs=16):
    from mathutils import Vector as V
    d = V(p2) - V(p1)
    if d.length > 1e-6:
        quat = d.to_track_quat('Z', 'Y')
        mat = (Matrix.Translation((V(p1) + V(p2)) / 2)
               @ quat.to_matrix().to_4x4())
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True,
                              segments=segs, radius1=r, radius2=r,
                              depth=d.length, matrix=mat)
    for p in (p1, p2):
        bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=segs // 2,
                                  radius=r, matrix=Matrix.Translation(p))


def make_creature():
    bm = bmesh.new()
    _add_capsule(bm, (-16, 0, 22), (16, 0, 22), 11.0)
    gt = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            hx, hy = 11 * sx, 7 * sy
            _add_capsule(bm, (hx, hy, 14.5), (hx, hy, 5), 2.0, segs=12)
            bmesh.ops.create_uvsphere(
                bm, u_segments=16, v_segments=10, radius=5.5,
                matrix=Matrix.Translation((hx, hy, 5)))
            gt.append(Vector((hx, hy, 12.0)))
    _add_capsule(bm, (14, 0, 30), (28, 0, 38), 3.2, segs=12)
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=8.0,
                              matrix=Matrix.Translation((33, 0, 41)))
    gt.append(Vector((21.0, 0, 34.0)))
    me = bpy.data.meshes.new("creature")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("creature", me)
    bpy.context.scene.collection.objects.link(ob)
    r = ob.modifiers.new("rm", 'REMESH')
    r.mode = 'VOXEL'
    r.voxel_size = 0.25
    fsw._apply_modifiers_inplace(ob)
    bpy.context.view_layer.update()
    return ob, gt


def run_detection_cases(results):
    wipe_scene()
    entry = {"case": "detect_creature"}
    try:
        ob, gt = make_creature()
        n_verts = len(ob.data.vertices)
        t0 = time.time()
        cands = det.detect_necks_blender(ob, resolution=96, sensitivity=0.25)
        dt = time.time() - t0
        matched = []
        for g in gt:
            best = min(((c["world_pos"] - g).length, i)
                       for i, c in enumerate(cands)) if cands else (1e9, -1)
            matched.append(best[0] <= 6.0)
        ok = (n_verts > 100000 and sum(matched) >= 4 and len(cands) <= 30
              and dt < 60.0)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "verts=%d matched=%d/5 cands=%d time=%.1fs"
                % (n_verts, sum(matched), len(cands), dt)],
            "verts": n_verts,
            "gt_matched": "%d/5" % sum(matched),
            "candidates": len(cands),
            "top_scores": [round(c["score"], 2) for c in cands[:6]],
            "seconds": round(dt, 1),
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()

    wipe_scene()
    entry = {"case": "detect_sphere_negative"}
    try:
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24,
                                  radius=20.0,
                                  matrix=Matrix.Translation((0, 0, 20)))
        ob = obj_from_bm(bm, "plain_sphere")
        cands = det.detect_necks_blender(ob, resolution=96, sensitivity=0.25)
        ok = len(cands) == 0
        entry.update({"ok": ok,
                      "failures": [] if ok else
                      ["expected 0 candidates, got %d" % len(cands)],
                      "candidates": len(cands)})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()

    wipe_scene()
    entry = {"case": "detect_real_stl"}
    stl = os.environ.get("VIBECUT_REAL_STL", "")
    if not stl or not os.path.exists(stl):
        entry.update({"ok": True, "skipped": "VIBECUT_REAL_STL not set or not found"})
    else:
        try:
            t0 = time.time()
            bpy.ops.wm.stl_import(filepath=stl)
            obs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
            ob = max(obs, key=lambda o: len(o.data.vertices))
            t_imp = time.time() - t0
            n_verts = len(ob.data.vertices)
            t0 = time.time()
            cands = det.detect_necks_blender(ob, resolution=96,
                                             sensitivity=0.25)
            dt = time.time() - t0
            ok = len(cands) >= 3 and dt < 120.0
            entry.update({
                "ok": ok,
                "failures": [] if ok else [
                    "cands=%d time=%.1fs" % (len(cands), dt)],
                "verts": n_verts,
                "import_seconds": round(t_imp, 1),
                "candidates": len(cands),
                "top": [[round(v, 1) for v in list(c["world_pos"])] +
                        [round(c["score"], 2), round(c["radius_world"], 1)]
                        for c in cands[:8]],
                "seconds": round(dt, 1),
            })
        except Exception as e:
            entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_quad_convert_case(results):
    wipe_scene()
    entry = {"case": "quad_convert"}
    try:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=30.0)
        for _ in range(6):
            bmesh.ops.subdivide_edges(
                bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        vol_before = bm.calc_volume(signed=False)
        me = bpy.data.meshes.new("dense_box")
        bm.to_mesh(me)
        bm.free()
        faces_in = len(me.polygons)

        fb, fa, sharp_n, q, ng, tr = mt._quad_convert_mesh(me, 25.0, 4.0)

        bm = bmesh.new()
        bm.from_mesh(me)
        vol_after = bm.calc_volume(signed=False)
        sharp_after = 0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                try:
                    if math.degrees(e.calc_face_angle()) > 80:
                        sharp_after += 1
                except ValueError:
                    pass
        xs = [v.co.x for v in bm.verts]
        span = max(xs) - min(xs)
        bm.free()

        reduction = 1 - fa / max(fb, 1)
        vol_dev = abs(vol_after - vol_before) / vol_before
        ok = (faces_in > 40000 and reduction > 0.95
              and sharp_after == 12 and vol_dev < 0.005
              and abs(span - 30.0) < 0.01)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "in=%d out=%d red=%.2f sharp90=%d voldev=%.4f span=%.2f"
                % (fb, fa, reduction, sharp_after, vol_dev, span)],
            "faces": "%d -> %d (%d%% fewer)" % (fb, fa,
                                                round(reduction * 100)),
            "sharp_90deg_edges": sharp_after,
            "volume_deviation": round(vol_dev, 5),
        })
        bpy.data.meshes.remove(me)
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_scale_guard_case(results):
    wipe_scene()
    entry = {"case": "supports_bed_guard"}
    try:
        bm = bmesh.new()
        add_box(bm, 0, 0, 0, 900, 400, 400)
        add_box(bm, 0, 0, 900, 950, 800, 600)
        ob = obj_from_bm(bm, "giant")
        t0 = time.time()
        err = None
        try:
            fsw.run_pipeline(ob, fsw.Params(),
                             collection=bpy.context.scene.collection)
        except RuntimeError as e:
            err = str(e)
        dt = time.time() - t0
        ok = (err is not None and "Scale the model" in err and dt < 10.0)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "err=%r time=%.1fs" % (err, dt)],
            "refused_in_seconds": round(dt, 1),
            "message": (err or "")[:140],
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_dense_proxy_case(results):
    wipe_scene()
    entry = {"case": "supports_dense_proxy"}
    try:
        bm = bmesh.new()
        add_box(bm, 0, 0, 0, 20, 8, 8)
        add_box(bm, 0, 0, 20, 24, 40, 40)
        for _ in range(7):
            bmesh.ops.subdivide_edges(
                bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        ob = obj_from_bm(bm, "dense_table")
        n_tris = len(ob.data.polygons)
        Pd = fsw.Params()
        Pd.style = "SOLID"
        t0 = time.time()
        rep = fsw.run_pipeline(ob, Pd,
                               collection=bpy.context.scene.collection)
        dt = time.time() - t0
        proxied = any("simplified copy" in m for m in rep["messages"])
        ok = (n_tris > 250000 and proxied
              and rep["validation"].get("all_pass", False) and dt < 120.0)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "tris=%d proxied=%s pass=%s time=%.1fs"
                % (n_tris, proxied,
                   rep["validation"].get("all_pass"), dt)],
            "tris": n_tris,
            "proxied": proxied,
            "all_pass": rep["validation"].get("all_pass", False),
            "seconds": round(dt, 1),
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_pins_case(results):
    for style, label in (("PINS", "pins"), ("SOLID", "solid")):
        wipe_scene()
        entry = {"case": "supports_%s" % label}
        try:
            ob = make_suzanne()
            P = fsw.Params()
            P.style = style
            t0 = time.time()
            rep = fsw.run_pipeline(ob, P,
                                   collection=bpy.context.scene.collection)
            dt = time.time() - t0
            sup = (bpy.data.objects.get(rep["support_object"])
                   if rep["support_object"] else None)
            sup_verts = len(sup.data.vertices) if sup else 0
            entry.update({
                "ok": rep["support_object"] is not None and dt < 60.0,
                "failures": [] if (rep["support_object"] and dt < 60.0)
                else ["no support or too slow (%.1fs)" % dt],
                "support_verts": sup_verts,
                "strategies": rep["strategies"],
                "seconds": round(dt, 1),
            })
            entry["_verts"] = sup_verts
        except Exception as e:
            entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-1500:]})
        results.append(entry)
        print("CASE_RESULT " + json.dumps(
            {k: v for k, v in entry.items() if k != "_verts"}))
        sys.stdout.flush()

    pins = next((r for r in results if r["case"] == "supports_pins"), None)
    solid = next((r for r in results if r["case"] == "supports_solid"), None)
    entry = {"case": "supports_pins_lighter"}
    if pins and solid and pins.get("_verts") and solid.get("_verts"):
        ratio = pins["_verts"] / max(solid["_verts"], 1)
        ok = ratio < 0.5
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "pins=%d solid=%d ratio=%.2f"
                % (pins["_verts"], solid["_verts"], ratio)],
            "pin_verts": pins["_verts"],
            "solid_verts": solid["_verts"],
            "ratio": round(ratio, 3),
        })
    else:
        entry.update({"ok": False, "failures": ["missing pin/solid data"]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_color_shell_case(results):
    entry = {"case": "color_shell"}
    fails = []
    try:
        wipe_scene()
        me = bpy.data.meshes.new("color_shell")
        ob = bpy.data.objects.new("color_shell", me)
        bpy.context.scene.collection.objects.link(ob)
        base = bpy.data.materials.new("base")
        red = bpy.data.materials.new("red")
        me.materials.append(base)
        me.materials.append(red)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.create_cube(bm, size=2.0,
                              matrix=Matrix.Translation((5, 0, 0)))
        bm.verts.ensure_lookup_table()
        for f in bm.faces:
            f.material_index = 1 if f.calc_center_median().x < 2.5 else 0
        for v in bm.verts:
            v.select = False
        next(v for v in bm.verts if v.co.x < 2.5).select = True

        faces = mt._shell_faces(bm)
        if len(faces) != 6:
            fails.append("shell has %d faces (want 6)" % len(faces))
        mt.paint_shell(me, bm, "AVOCADO")
        a = [f for f in bm.faces if f.calc_center_median().x < 2.5]
        b = [f for f in bm.faces if f.calc_center_median().x >= 2.5]
        if mt._shell_color(me, a) != "AVOCADO":
            fails.append("cube A not Avocado")
        if any(f.material_index != 0 for f in b):
            fails.append("cube B was touched")
        mt.paint_shell(me, bm, "SAGE")
        if mt._shell_color(me, a) != "SAGE":
            fails.append("repaint to Sage failed")
        mt.paint_shell(me, bm, None)
        a = [f for f in bm.faces if f.calc_center_median().x < 2.5]
        if any(f.material_index != 1 for f in a):
            fails.append("cancel did not restore slot 1: %s"
                         % sorted({f.material_index for f in a}))
        if mt._shell_color(me, a) is not None:
            fails.append("still reads as painted after cancel")
        bm.free()
        entry.update({"ok": not fails, "failures": fails})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry, default=str))
    sys.stdout.flush()


def run_heatmap_case(results):
    wipe_scene()
    entry = {"case": "overhang_heatmap"}
    try:
        import numpy as np
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=20.0)
        ob = obj_from_bm(bm, "hm_cube")
        stats = fsw.build_overhang_heatmap(ob, 45.0)
        attr = ob.data.color_attributes.get("VibeCut_Overhang")
        n_loops = len(ob.data.loops)
        cols = np.empty(n_loops * 4, dtype=np.float32)
        attr.data.foreach_get("color", cols)
        cols = cols.reshape(n_loops, 4)
        has_red = bool((cols[:, 0] > 0.7).any() and (cols[:, 1] < 0.2).any())
        has_green = bool((cols[:, 1] > 0.6).any() and (cols[:, 0] < 0.2).any())
        pct = stats["pct_supported"]
        worst = stats["worst_deg"]
        ok = (attr is not None and attr.domain == 'CORNER'
              and 12.0 < pct < 22.0
              and 88.0 < worst <= 90.0
              and has_red and has_green)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "pct=%.1f worst=%.1f red=%s green=%s domain=%s"
                % (pct, worst, has_red, has_green,
                   attr.domain if attr else None)],
            "pct_supported": round(pct, 1),
            "worst_deg": round(worst, 1),
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1500:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def run_inverted_normals_case(results):
    wipe_scene()
    entry = {"case": "supports_inverted_normals"}
    try:
        reps = {}
        for label, flip in (("normal", False), ("inverted", True)):
            wipe_scene()
            ob = make_sphere()
            if flip:
                ob.data.flip_normals()
            rep = fsw.run_pipeline(ob, fsw.Params(),
                                   collection=bpy.context.scene.collection)
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            vol = bm.calc_volume(signed=True)
            bm.free()
            reps[label] = (rep, vol)
        (rn, _), (ri, vol_i) = reps["normal"], reps["inverted"]
        blob = " ".join(ri["messages"]).lower()
        fails = []
        if vol_i <= 0:
            fails.append("model still inside-out (signed volume %.0f)" % vol_i)
        if "inside-out" not in blob:
            fails.append("no inside-out message")
        if ri["islands"] != rn["islands"]:
            fails.append("islands %s vs %s with correct faces"
                         % (ri["islands"], rn["islands"]))
        if not ri["support_object"]:
            fails.append("no supports generated")
        entry.update({"ok": not fails, "failures": fails,
                      "islands": [rn["islands"], ri["islands"]]})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def make_wall_shelf():
    bm = bmesh.new()
    add_box(bm, 2, 0, 0, 40, 4, 20)
    add_box(bm, 10, 0, 25, 28, 12, 20)
    ob = obj_from_bm(bm, "wall_shelf")
    r = ob.modifiers.new("rm", 'REMESH')
    r.mode = 'VOXEL'
    r.voxel_size = 0.5
    fsw._apply_modifiers_inplace(ob)
    return ob


def make_socket_ball():
    def base(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24,
                                  radius=20.0,
                                  matrix=Matrix.Translation((0, 0, 20)))

    def cutter(bm):
        for p in ((19, 0, 22), (-19, 0, 22), (0, 19, 26), (0, -19, 14)):
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16,
                                      radius=8.0,
                                      matrix=Matrix.Translation(p))
    return boolean_diff("socket_ball", base, cutter)


CLEAR_CASES = [
    ("clear_wall_shelf", make_wall_shelf),
    ("clear_socket_ball", make_socket_ball),
]


def run_clear_cases(results):
    for name, builder in CLEAR_CASES:
        wipe_scene()
        t0 = time.time()
        entry = {"case": name}
        try:
            ob = builder()
            P = fsw.Params()
            P.style = "CLEAR"
            rep = fsw.run_pipeline(ob, P,
                                   collection=bpy.context.scene.collection)
            v = rep["validation"]
            att = rep["attempts"][-1]
            ko = v.get("keepout", {})
            fails = []
            if not rep["support_object"]:
                fails.append("no supports")
            if ko.get("violations", 1) != 0:
                fails.append("keepout violations %s (min gap %s)"
                             % (ko.get("violations"), ko.get("min_gap_mm")))
            if att.get("model_rests", 1) != 0:
                fails.append("model rests %s" % att.get("model_rests"))
            entry.update({"ok": not fails, "failures": fails,
                          "tips": att.get("tips"),
                          "posts": att.get("bed_posts"),
                          "unreachable": att.get("unreachable"),
                          "keepout": ko,
                          "seconds": round(time.time() - t0, 1)})
        except Exception as e:
            entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-2500:],
                          "seconds": round(time.time() - t0, 1)})
        results.append(entry)
        print("CASE_RESULT " + json.dumps(entry))
        sys.stdout.flush()


def _tool_sphere(name="tsphere", r=20.0, seg=48, rings=24):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings,
                              radius=r)
    return obj_from_bm(bm, name)


def _case_prep_messy():
    ob = _tool_sphere()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces
                               if f.calc_center_median().z > 17.0],
                     context='FACES')
    bmesh.ops.split_edges(bm, edges=bm.edges[:])
    bmesh.ops.create_cube(bm, size=0.5,
                          matrix=Matrix.Translation((40, 0, 0)))
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.rotation_euler = (0.3, 0.0, 0.0)
    bpy.context.view_layer.update()
    log, rep = tl.prep_new_model(ob, {})
    fails = []
    if not rep["watertight"]:
        fails.append("not watertight: %s" % rep)
    if rep["inside_out"]:
        fails.append("still inside-out")
    if rep["shells"] != 1:
        fails.append("%d shells (crumb kept?)" % rep["shells"])
    if abs(min((ob.matrix_world @ v.co).z for v in ob.data.vertices)) > 1e-4:
        fails.append("not on the bed")
    if tuple(ob.rotation_euler) != (0.0, 0.0, 0.0):
        fails.append("rotation not applied")
    return fails, {"log": log}


def _case_fill_round():
    ob = _tool_sphere()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces
                               if f.calc_center_median().z > 14.0],
                     context='FACES')
    loop = [e for e in bm.edges if e.is_boundary]
    tl.fill_hole_round(bm, loop)
    dev = max(abs(v.co.length - 20.0) for v in bm.verts)
    bnd = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    fails = []
    if bnd:
        fails.append("%d open edges left" % bnd)
    if dev > 0.35:
        fails.append("patch off the sphere by %.3f mm" % dev)
    return fails, {"max_dev_mm": round(dev, 4)}


def _case_make_round():
    import random as _r
    rng = _r.Random(3)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=10.0)
    for v in bm.verts:
        v.co *= 1.0 + rng.uniform(-0.08, 0.08)
    c, r, mv = tl.make_round(bm, bm.verts[:])
    dev = max(abs((v.co - c).length - r) for v in bm.verts)
    bm.free()
    fails = [] if dev < 1e-4 and abs(r - 10.0) < 0.5 else \
        ["dev %.5f r %.3f" % (dev, r)]
    return fails, {"radius": round(r, 3)}


def _case_flat_bottom():
    ob = _tool_sphere()
    ob.location = (0, 0, 20)
    bpy.context.view_layer.update()
    tl.flat_bottom(ob, 2.0)
    rep = tl.mesh_report(ob)
    zs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]
    on_bed = sum(1 for z in zs if abs(z) < 1e-4)
    fails = []
    if not rep["watertight"]:
        fails.append("not watertight")
    if abs(min(zs)) > 1e-4 or on_bed < 8:
        fails.append("no flat base (min z %.4f, %d verts on bed)"
                     % (min(zs), on_bed))
    if abs(rep["dims_mm"][2] - 38.0) > 0.05:
        fails.append("height %.3f, expected 38" % rep["dims_mm"][2])
    return fails, {"dims": rep["dims_mm"]}


def _read_stl(path):
    import numpy as np
    with open(path, "rb") as f:
        f.read(80)
        n = int(np.frombuffer(f.read(4), dtype="<u4")[0])
        rec = np.frombuffer(f.read(), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                             ("a", "<u2")])
    assert len(rec) == n
    return rec["v"].astype("float64")


def _stl_volume(v):
    import numpy as np
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def _case_export_stls():
    import shutil
    import numpy as np
    scene = bpy.context.scene
    folder = os.path.join(OUT_DIR, "export_stls")
    shutil.rmtree(folder, ignore_errors=True)
    fails = []

    ball = _tool_sphere("ball", r=10.0)
    ball.location = (50, 20, 30)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 1, 1, 1)
    box = obj_from_bm(bm, "box.a")
    box.scale = (10, 20, 30)
    box.rotation_euler = (0, 0, math.radians(90))
    box.location = (-40, 0, 5)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 1, 1, 1)
    twin = obj_from_bm(bm, "box_a")
    twin.scale = (-4, 4, 4)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 6, 6, 6)
    add_box(bm, 30, 0, 0, 3, 3, 3)
    add_box(bm, 33, 0, 0, 0.3, 0.3, 0.3)
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=8.0,
                              matrix=Matrix.Translation((0, 40, 8)))
    inner = bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=5.0,
                                      matrix=Matrix.Translation((0, 40, 8)))
    bmesh.ops.reverse_faces(bm, faces=list({f for v in inner["verts"] for f in v.link_faces}))
    kit = obj_from_bm(bm, "kit")
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 4, 12, 4)
    add_box(bm, 0, 0, 2, 9, 4, 4)
    cross = obj_from_bm(bm, "cross")
    cross.location = (60, 60, 0)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=5.0)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z > 2.5],
                     context='FACES')
    cup = obj_from_bm(bm, "cup")
    cup.location = (0, -40, 0)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=5.0)
    bmesh.ops.split_edges(bm, edges=bm.edges[:])
    soup = obj_from_bm(bm, "soup")
    soup.location = (0, -60, 0)
    for nm, loose in (("sliver", False), ("sliversoup", True)):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=5.0)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        e0 = max(bm.edges, key=lambda e: e.calc_length())
        e0.verts[0].co = e0.verts[1].co
        if loose:
            bmesh.ops.split_edges(bm, edges=bm.edges[:])
        o_ = obj_from_bm(bm, nm)
        o_.location = (30 if loose else 15, -60, 0)
    hidden = _tool_sphere("hidden", r=3.0)
    hidden.hide_set(True)
    bpy.context.view_layer.update()
    before = {o.name: (len(o.data.vertices), tuple(o.location)) for o in bpy.data.objects}

    for o in bpy.data.objects:
        o.select_set(False)
    obs = tl.export_candidates(bpy.context)
    names = sorted(o.name for o in obs)
    if names != ["ball", "box.a", "box_a", "cross", "cup", "kit", "sliver", "sliversoup", "soup"]:
        fails.append("nothing selected should mean every visible mesh: %s" % names)
    out = tl.export_stls(obs, folder, scene, on_bed=True, bodies=True)
    by = {d["name"]: d for d in out}
    want = {"ball", "box_a", "box_a_2", "cross", "cup", "soup", "sliver", "sliversoup",
            "kit_part_01_of_03", "kit_part_02_of_03", "kit_part_03_of_03"}
    if set(by) != want:
        fails.append("files %s" % sorted(by))
    files = sorted(os.listdir(folder))
    if len(files) != len(want) or not all(f.endswith(".stl") for f in files):
        fails.append("folder holds %s" % files)

    def size_of(name):
        v = _read_stl(by[name]["file"]).reshape(-1, 3)
        return v.max(0) - v.min(0), v.min(0), v.max(0)

    info = {}
    if set(by) == want:
        sz, lo, hi = size_of("ball")
        if np.abs(sz - 20.0).max() > 0.2 or abs(lo[2]) > 1e-4 or np.abs(lo[:2] + hi[:2]).max() > 1e-3:
            fails.append("ball: size %s, lowest %.4f, not centred on the bed" % (sz.round(2), lo[2]))
        sz, lo, hi = size_of("box_a")
        if np.abs(sz - (20, 10, 30)).max() > 1e-3 or abs(lo[2]) > 1e-4:
            fails.append("turned and scaled box: size %s" % sz.round(3))
        v = _read_stl(by["box_a_2"]["file"])
        info["mirrored_volume"] = round(_stl_volume(v), 2)
        if abs(_stl_volume(v) - 64.0) > 0.01:
            fails.append("mirrored box: volume %.3f, should be +64 (outside out)" % _stl_volume(v))
        vols = [round(_stl_volume(_read_stl(by["kit_part_%02d_of_03" % i]["file"])), 1)
                for i in (1, 2, 3)]
        info["kit_volumes"] = vols
        hollow = 4.0 / 3.0 * math.pi * (8.0 ** 3 - 5.0 ** 3)
        if not (0.96 * hollow < vols[0] < hollow and vols[1:] == [216.0, 27.0]):
            fails.append("kit: volumes %s, expected hollow ball %.0f, 216, 27" % (vols, hollow))
        if by["kit_part_03_of_03"]["tris"] != 24 or "1 crumb" not in by["kit_part_03_of_03"]["note"]:
            fails.append("the crumb is not with the small cube: %d triangles, note %r" % (
                by["kit_part_03_of_03"]["tris"], by["kit_part_03_of_03"]["note"]))
        if by["cross"]["tris"] != 24:
            fails.append("two blocks pushed into each other: %d triangles in the file" % by["cross"]["tris"])
        if by["cup"]["open_edges"] == 0:
            fails.append("the open cup is called closed")
        closed = [n for n in want if n != "cup" and by[n]["open_edges"]]
        if closed:
            fails.append("called open, but closed: %s" % closed)
        if by["soup"]["tris"] != 528 or \
                abs(_stl_volume(_read_stl(by["soup"]["file"])) - 4.0 / 3.0 * math.pi * 125) > 20:
            fails.append("the ball with split edges did not come out as one ball")

    shutil.rmtree(folder, ignore_errors=True)
    ball.select_set(True)
    kit.select_set(True)
    obs = tl.export_candidates(bpy.context)
    if sorted(o.name for o in obs) != ["ball", "kit"]:
        fails.append("selection not honoured: %s" % [o.name for o in obs])
    out = tl.export_stls(obs, folder, scene, on_bed=False, bodies=False)
    if sorted(d["name"] for d in out) != ["ball", "kit"]:
        fails.append("in place: files %s" % [d["name"] for d in out])
    else:
        v = _read_stl(out[0]["file"]).reshape(-1, 3)
        mid = (v.min(0) + v.max(0)) * 0.5
        if np.abs(mid - (50, 20, 30)).max() > 0.05:
            fails.append("in place: the ball's middle is at %s" % mid.round(2))
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 0.001
    out = tl.export_stls([ball], folder, scene)
    if abs(max(out[0]["size"]) - 20.0) > 0.2:
        fails.append("unit scale 0.001: ball is %.2f mm" % max(out[0]["size"]))
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.system = 'NONE'

    bm = bmesh.new()
    for i in range(300):
        add_box(bm, (i % 20) * 3.0, (i // 20) * 3.0, 0, 1, 1, 1)
    crumbs = obj_from_bm(bm, "crumbs")
    out = tl.export_stls([crumbs], folder, scene)
    if len(out) != 1 or "loose bodies" not in out[0]["note"]:
        fails.append("300 loose bodies: %d files, note %r" % (len(out), out[0]["note"] if out else ""))
    bpy.data.objects.remove(crumbs)

    after = {o.name: (len(o.data.vertices), tuple(o.location)) for o in bpy.data.objects}
    if after != before:
        fails.append("the export changed the scene")
    if tl.default_export_folder([ball]).replace("\\", "/").split("/")[-1] != "ball_stl":
        fails.append("default folder %s" % tl.default_export_folder([ball]))
    info["files"] = len(want)
    return fails, info


def _world_pts(ob):
    import numpy as np
    mw = np.array(ob.matrix_world)
    P = np.array([v.co[:] for v in ob.data.vertices])
    return P @ mw[:3, :3].T + mw[:3, 3]


def _half_ball(name, r=10.0, peg=False):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                           plane_co=(0, 0, 0), plane_no=(0, 0, -1), clear_outer=True)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if peg:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=2.0, radius2=2.0,
                              depth=6.0, matrix=Matrix.Translation((0, 0, -3.0)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return obj_from_bm(bm, name)


def _case_print_layout():
    import shutil
    import numpy as np
    scene = bpy.context.scene
    fails, info = [], {}

    dome = _half_ball("dome")
    dome.rotation_euler = (math.radians(180), 0, 0)
    dome.location = (0, 0, 30)
    side = _half_ball("side")
    side.rotation_euler = (0, math.radians(90), 0)
    side.location = (40, 0, 30)
    pegged = _half_ball("pegged", peg=True)
    pegged.location = (80, 0, 30)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 60, 10, 5)
    slab = obj_from_bm(bm, "slab")
    slab.location = (120, 0, 0)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 20, 20, 20)
    cube = obj_from_bm(bm, "cube")
    cube.location = (160, 0, 7)
    cube.rotation_euler = (0, 0, math.radians(90))
    bpy.ops.mesh.primitive_torus_add(major_radius=30.0, minor_radius=3.0, major_segments=48,
                                     minor_segments=12, location=(220, 0, 33),
                                     rotation=(math.radians(90), 0, 0))
    ring = bpy.context.active_object
    ring.name = "ring"
    ring.select_set(False)
    obs = [dome, side, pegged, slab, cube]
    bpy.context.view_layer.update()
    before = {o.name: [list(r) for r in o.matrix_world] for o in obs}
    cube_rot = np.array(cube.matrix_world)[:3, :3].copy()

    rep = tl.print_layout(obs, scene, bed=(256.0, 256.0), gap=5.0)
    by = {d["name"]: d for d in rep["pieces"]}
    info["beds"] = rep["beds"]
    if rep["beds"] != 1 or rep["too_big"]:
        fails.append("five small pieces: %d beds, too big %s" % (rep["beds"], rep["too_big"]))
    for ob in obs:
        P = _world_pts(ob)
        if abs(P[:, 2].min()) > 1e-4:
            fails.append("%s does not sit on the bed (lowest %.4f)" % (ob.name, P[:, 2].min()))
        if np.abs(P[:, :2]).max() > 128.0:
            fails.append("%s is off the bed" % ob.name)
    for ob in (dome, side):
        P = _world_pts(ob)
        on_bed = int((P[:, 2] < 1e-3).sum())
        if abs(P[:, 2].max() - 10.0) > 0.05 or on_bed < 30:
            fails.append("%s: flat face not on the bed (height %.2f, %d points down)"
                         % (ob.name, P[:, 2].max(), on_bed))
    tip = np.array(pegged.matrix_world @ Vector((0, 0, -6.0)))
    info["peg_tip_height"] = round(float(tip[2]), 2)
    if tip[2] < 1.0:
        fails.append("the peg points at the bed (tip %.2f above it)" % tip[2])
    P = _world_pts(slab)
    sz = P.max(0) - P.min(0)
    if abs(sz[2] - 5.0) > 1e-3 or abs(sz[0] - 60.0) > 1e-3:
        fails.append("slab lies %s, expected 60 x 10 x 5" % sz.round(2))
    if not np.allclose(np.array(cube.matrix_world)[:3, :3], cube_rot, atol=1e-5) or by["cube"]["turned"]:
        fails.append("the cube was turned for nothing")
    if not (by["dome"]["turned"] and by["side"]["turned"] and by["slab"]["turned"]):
        fails.append("turned flags: %s" % {k: v["turned"] for k, v in by.items()})
    boxes = [(o.name, _world_pts(o)) for o in obs]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            gap = np.maximum(a.min(0)[:2] - b.max(0)[:2], b.min(0)[:2] - a.max(0)[:2]).max()
            if gap < 5.0 - 1e-3:
                fails.append("%s and %s are %.2f apart, not 5" % (boxes[i][0], boxes[j][0], gap))
    beds = bpy.data.collections.get(tl.LAYOUT_COLL)
    if beds is None or len(beds.objects) != 1 or len(beds.objects[0].data.polygons):
        fails.append("no bed outline (or it has faces)")

    rr = tl.print_layout([ring], scene, bed=(256.0, 256.0), gap=5.0)
    P = _world_pts(ring)
    info["ring_height"] = round(float(P[:, 2].max() - P[:, 2].min()), 2)
    if info["ring_height"] > 6.5:
        fails.append("the thin ring stands on its edge (%.1f tall)" % info["ring_height"])
    tl.layout_back()
    bpy.data.objects.remove(ring)
    tl.print_layout(obs, scene, bed=(256.0, 256.0), gap=5.0)

    folder = os.path.join(OUT_DIR, "print_layout")
    shutil.rmtree(folder, ignore_errors=True)
    for o in bpy.data.objects:
        o.select_set(False)
    out = tl.export_stls(tl.export_candidates(bpy.context), folder, scene)
    names = sorted(d["name"] for d in out)
    if names != ["cube", "dome", "pegged", "side", "slab"]:
        fails.append("export after the layout: %s" % names)
    else:
        v = _read_stl([d for d in out if d["name"] == "dome"][0]["file"]).reshape(-1, 3)
        if abs(v[:, 2].max() - 10.0) > 0.05:
            fails.append("exported dome is %.2f tall, not 10" % v[:, 2].max())
    if [o.name for o in tl.layout_candidates(bpy.context)] != ["cube", "dome", "pegged", "side", "slab"]:
        fails.append("the bed outline counts as a piece")

    tl.print_layout(obs, scene, bed=(256.0, 256.0), gap=5.0)
    n = tl.layout_back()
    after = {o.name: [list(r) for r in o.matrix_world] for o in obs}
    worst = max(abs(a - b) for k in before for ra, rb in zip(before[k], after[k])
                for a, b in zip(ra, rb))
    if n != 5 or worst > 1e-5:
        fails.append("Back to Assembled: %d pieces, off by %.6f" % (n, worst))
    if bpy.data.collections.get(tl.LAYOUT_COLL) is not None or any(
            o.get(tl.LAYOUT_PROP) is not None for o in obs):
        fails.append("Back to Assembled left the outline or the marks behind")

    rep = tl.print_layout(obs, scene, bed=(256.0, 256.0), gap=5.0, turn=False)
    P = _world_pts(dome)
    if any(d["turned"] for d in rep["pieces"]) or abs(P[:, 2].min()) > 1e-4 or \
            int((P[:, 2] > 10.0 - 1e-3).sum()) < 30:
        fails.append("Turn Best Side Down off: the dome was turned")
    tl.layout_back()

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    plates = []
    for i in range(12):
        bm = bmesh.new()
        add_box(bm, 0, 0, 0, 4, 100, 60)
        o = obj_from_bm(bm, "plate%02d" % i)
        o.location = (i * 7.0, 0, 0)
        plates.append(o)
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 10, 300, 40)
    giant = obj_from_bm(bm, "giant")
    rep = tl.print_layout(plates + [giant], scene, bed=(256.0, 256.0), gap=5.0)
    on = {}
    for d in rep["pieces"]:
        on.setdefault(d["bed"], []).append(d["name"])
    info["per_bed"] = sorted(len(v) for v in on.values())
    if rep["beds"] != 3 or info["per_bed"] != [1, 6, 6] or rep["too_big"] != ["giant"]:
        fails.append("12 plates + a giant: %d beds %s, too big %s"
                     % (rep["beds"], info["per_bed"], rep["too_big"]))
    step = 256.0 + tl.LAYOUT_PLATE_SPACE
    for o in plates:
        P = _world_pts(o)
        k = by_bed = [d["bed"] for d in rep["pieces"] if d["name"] == o.name][0]
        if P[:, 0].min() < k * step - 128.0 - 1e-3 or P[:, 0].max() > k * step + 128.0 + 1e-3 \
                or np.abs(P[:, 1]).max() > 128.0 + 1e-3 or abs(P[:, 2].min()) > 1e-4:
            fails.append("%s is not on bed %d" % (o.name, k + 1))
    for i in range(len(plates)):
        for j in range(i + 1, len(plates)):
            a, b = _world_pts(plates[i]), _world_pts(plates[j])
            gap = np.maximum(a.min(0)[:2] - b.max(0)[:2], b.min(0)[:2] - a.max(0)[:2]).max()
            if gap < 5.0 - 1e-3:
                fails.append("plates %d and %d are %.2f apart" % (i, j, gap))
    if len(bpy.data.collections[tl.LAYOUT_COLL].objects) != 3:
        fails.append("bed outlines: %d, expected 3" % len(bpy.data.collections[tl.LAYOUT_COLL].objects))
    tl.layout_back()
    return fails, info


def _case_thin_walls():
    bm = bmesh.new()
    add_box(bm, 0, 0, 0, 0.6, 20, 20)
    plate = obj_from_bm(bm, "plate")
    bm = bmesh.new()
    add_box(bm, 40, 0, 0, 20, 20, 20)
    cube = obj_from_bm(bm, "cube")
    tp = tl.thin_wall_faces(plate, 1.2)
    tc = tl.thin_wall_faces(cube, 1.2)
    fails = []
    if len(tp) < 2:
        fails.append("plate: only %d thin faces" % len(tp))
    if tc:
        fails.append("cube: %d false thin faces" % len(tc))
    return fails, {"plate_thin": len(tp)}


def _case_symmetrize():
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=10.0)
    for v in bm.verts:
        if v.co.x > 0 and v.co.y > 0 and v.co.z > 0:
            v.co.x = 9.0
    tl.symmetrize(bm, "X", 0.001)
    xs = sorted(round(v.co.x, 3) for v in bm.verts)
    bm.free()
    fails = [] if xs[0] == -9.0 and xs[-1] == 9.0 else \
        ["'+X -> -X' did not keep the +X side: x range %s..%s"
         % (xs[0], xs[-1])]
    return fails, {}


def _case_even_remesh():
    ob = _tool_sphere()
    tl.voxel_remesh(ob, 1.0)
    rep = tl.mesh_report(ob)
    fails = []
    if rep["tris"] or rep["ngons"]:
        fails.append("%d tris %d ngons" % (rep["tris"], rep["ngons"]))
    if not rep["watertight"]:
        fails.append("not watertight")
    if "sharp_edge" in ob.data.attributes:
        sharp = np.zeros(len(ob.data.edges), dtype=bool)
        ob.data.attributes["sharp_edge"].data.foreach_get("value", sharp)
        if sharp.any():
            fails.append("%d edges marked sharp (Edit Mode draws them cyan)"
                         % int(sharp.sum()))
    return fails, {"faces": rep["faces"]}


def _case_scale_rotated():
    bm = bmesh.new()
    add_box(bm, 0, 0, -1.5, 1.5, 1.0, 2.0)
    ob = obj_from_bm(bm, "rot_box")
    ob.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.view_layer.update()
    tl.scale_to_size(ob, 100.0, "Z")
    zs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]
    h = max(zs) - min(zs)
    fails = [] if abs(h - 100.0) < 1e-3 else ["world height %.3f" % h]
    return fails, {"height": round(h, 3)}


def _case_straighten_wall():
    import random as _r
    rng = _r.Random(7)
    R, cols, rows = 40.0, 121, 9
    bm = bmesh.new()
    grid = []
    truth = []
    for i in range(cols):
        th = math.radians(120.0 * i / (cols - 1))
        frac = i / (cols - 1)
        zb, zt = 2.0 + 3.0 * frac, 12.0 + 5.0 * frac
        col = []
        for j in range(rows):
            z = zb + (zt - zb) * j / (rows - 1)
            rr = R + rng.uniform(-0.6, 0.6)
            corner = i in (0, cols - 1)
            zz = z + (0.0 if corner else
                      rng.uniform(-1.0, 1.0) if j == rows - 1 else
                      rng.uniform(-0.15, 0.15) if 0 < j < rows - 1 else 0.0)
            col.append(bm.verts.new((rr * math.cos(th), rr * math.sin(th),
                                     zz)))
            truth.append((th, j, zb, zt))
        grid.append(col)
    for i in range(cols - 1):
        for j in range(rows - 1):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1],
                          grid[i][j + 1]))
    verts = [v for col in grid for v in col]
    res = tl.straighten_wall(verts, Matrix.Identity(4), True, 'STRAIGHT', 9)
    rad = [math.hypot(v.co.x, v.co.y) for v in verts]
    rdev = max(abs(r - R) for r in rad)
    col_xy = max(max((c[k].co.xy - c[0].co.xy).length for k in range(rows))
                 for c in grid)
    top = max(abs(c[-1].co.z - (12.0 + 5.0 * i / (cols - 1)))
              for i, c in enumerate(grid))
    bot = max(abs(c[0].co.z - (2.0 + 3.0 * i / (cols - 1)))
              for i, c in enumerate(grid))
    order = all(c[j].co.z < c[j + 1].co.z for c in grid
                for j in range(rows - 1))
    bm.free()
    fails = []
    if rdev > 0.2:
        fails.append("curve off by %.3f mm" % rdev)
    if col_xy > 0.05:
        fails.append("not vertical: column spread %.3f mm" % col_xy)
    if top > 0.35 or bot > 0.35:
        fails.append("edges not straight: top %.3f bottom %.3f" % (top, bot))
    if not order:
        fails.append("rows crossed over")
    return fails, {"curve_dev": round(rdev, 3), "column_spread": round(col_xy, 4),
                   "top_dev": round(top, 3), "bottom_dev": round(bot, 3),
                   "stats": res}


def _case_straighten_thick_wall():
    import random as _r
    rng = _r.Random(11)
    bm = bmesh.new()
    sheets = []
    for R in (40.0, 38.0):
        grid = []
        for i in range(81):
            th = math.radians(90.0 * i / 80)
            col = [bm.verts.new(((R + rng.uniform(-0.3, 0.3)) * math.cos(th),
                                 (R + rng.uniform(-0.3, 0.3)) * math.sin(th),
                                 10.0 * j / 6)) for j in range(7)]
            grid.append(col)
        for i in range(80):
            for j in range(6):
                bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1],
                              grid[i][j + 1]))
        sheets.append(grid)
    for j in range(7):
        for i in (0, 80):
            bm.edges.new((sheets[0][i][j], sheets[1][i][j]))
    verts = [v for g in sheets for c in g for v in c]
    tl.straighten_wall(verts, Matrix.Identity(4), True, 'KEEP', 9)
    def radii(g, cols):
        return [math.hypot(v.co.x, v.co.y) for i in cols for v in g[i]]
    inner_cols, end_cols = range(2, 79), (0, 1, 79, 80)
    ro, ri = radii(sheets[0], range(81)), radii(sheets[1], range(81))
    thick = sum(ro) / len(ro) - sum(ri) / len(ri)
    mid = max(max(abs(r - 40.0) for r in radii(sheets[0], inner_cols)),
              max(abs(r - 38.0) for r in radii(sheets[1], inner_cols)))
    end = max(max(abs(r - 40.0) for r in radii(sheets[0], end_cols)),
              max(abs(r - 38.0) for r in radii(sheets[1], end_cols)))
    bm.free()
    fails = []
    if abs(thick - 2.0) > 0.15:
        fails.append("thickness %.3f mm (want 2)" % thick)
    if mid > 0.1:
        fails.append("interior off the curve by %.3f mm" % mid)
    if end > 0.3:
        fails.append("end columns off by %.3f mm" % end)
    return fails, {"thickness": round(thick, 3), "interior_dev": round(mid, 3),
                   "end_dev": round(end, 3)}


def _two_strips():
    bm = bmesh.new()

    def ring(n, r, z, ph=0.0):
        return [bm.verts.new((r * math.cos(2 * math.pi * i / n + ph),
                              r * math.sin(2 * math.pi * i / n + ph), z))
                for i in range(n)]

    def strip(r0, r1):
        n = len(r0)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    a_rim, a_bot = ring(32, 10.0, 0.0), ring(32, 10.0, -5.0)
    strip(a_bot, a_rim)
    b_rim, b_top = ring(20, 10.4, 0.3, 0.07), ring(20, 10.4, 5.0, 0.07)
    strip(b_rim, b_top)
    bm.normal_update()
    for e in bm.edges:
        e.select = all(abs(v.co.z) < 0.5 for v in e.verts)
    return bm


def _seam_report(bm):
    seam = [e for e in bm.edges if all(abs(v.co.z) < 0.5 for v in e.verts)]
    open_ = sum(1 for e in seam if len(e.link_faces) != 2)
    bnd = sum(1 for e in bm.edges if e.is_boundary)
    nonman = sum(1 for e in bm.edges if not e.is_manifold
                 and not e.is_boundary)
    zoff = max(abs(v.co.z) for e in seam for v in e.verts) if seam else 9
    return open_, bnd, nonman, zoff


def _case_snap_loop():
    fails = []
    bm = _two_strips()
    r0 = tl.snap_loop_to_loop(bm, Matrix.Identity(4), 'HIGHER', True, False)
    o0, _, _, _ = _seam_report(bm)
    bm.free()
    bm = _two_strips()
    r = tl.snap_loop_to_loop(bm, Matrix.Identity(4), 'HIGHER', True, True)
    o1, bnd, nonman, zoff = _seam_report(bm)
    bm.free()
    if r["missed"]:
        fails.append("%d verts missed" % r["missed"])
    if o1:
        fails.append("%d open seam edges with zip" % o1)
    if bnd != 52:
        fails.append("boundary edges %d (want 52)" % bnd)
    if nonman:
        fails.append("%d non-manifold edges" % nonman)
    if zoff > 1e-4:
        fails.append("seam not on target (z %.5f)" % zoff)
    return fails, {"open_without_zip": o0, "open_with_zip": o1,
                   "zipped": r["zipped"], "welded": r["welded"],
                   "boundary": bnd}


TOOL_CASES = [
    ("tools_scale_rotated", _case_scale_rotated),
    ("tools_prep_messy", _case_prep_messy),
    ("tools_fill_round", _case_fill_round),
    ("tools_make_round", _case_make_round),
    ("tools_straighten_wall", _case_straighten_wall),
    ("tools_straighten_thick_wall", _case_straighten_thick_wall),
    ("tools_snap_loop", _case_snap_loop),
    ("tools_flat_bottom", _case_flat_bottom),
    ("tools_export_stls", _case_export_stls),
    ("tools_print_layout", _case_print_layout),
    ("tools_thin_walls", _case_thin_walls),
    ("tools_symmetrize", _case_symmetrize),
    ("tools_even_remesh", _case_even_remesh),
]


def _degenerate_faces(bm):
    return [f for f in bm.faces
            if len({v.index for v in f.verts}) < 3 or f.calc_area() < 1e-12]


def _case_cc_nearest():
    fails = []
    for mat3, want in ((None, (0.5, 0.0)), (Matrix.Diagonal((10, 1, 1)),
                                            (0.0, 0.8))):
        bm = bmesh.new()
        g = {}
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                g[x, y] = bm.verts.new((x, y, 0))
        g[1, 0].co.x = 0.5
        g[0, 1].co.y = 0.8
        for x in (-1, 0):
            for y in (-1, 0):
                bm.faces.new((g[x, y], g[x + 1, y], g[x + 1, y + 1],
                              g[x, y + 1]))
        kept = cc.collapse_vertex(bm, g[0, 0], mat3)
        bm.verts.index_update()
        tag = "local" if mat3 is None else "scaled"
        if kept is None or tuple(round(c, 6) for c in kept.co[:2]) != want:
            fails.append("%s: kept %s, want %s"
                         % (tag, kept and kept.co[:2], want))
        if len(bm.verts) != 8 or len(bm.faces) != 4:
            fails.append("%s: %d verts %d faces (want 8 / 4)"
                         % (tag, len(bm.verts), len(bm.faces)))
        if _degenerate_faces(bm):
            fails.append("%s: degenerate faces left" % tag)
        bm.free()
    return fails, {}


def _case_cc_fan():
    bm = bmesh.new()
    n = 16
    c = bm.verts.new((0, 0, 0))
    rim = [bm.verts.new((5 * math.cos(2 * math.pi * i / n),
                         5 * math.sin(2 * math.pi * i / n), 0))
           for i in range(n)]
    for i in range(n):
        bm.faces.new((c, rim[i], rim[(i + 1) % n]))
    keep_co = [tuple(v.co) for v in rim[1:]] + [tuple(c.co)]
    kept = cc.collapse_vertex(bm, rim[0])
    fails = []
    if kept is None or kept not in (rim[1], rim[-1]):
        fails.append("did not merge into a rim neighbour")
    if len(bm.verts) != n or len(bm.faces) != n - 1:
        fails.append("%d verts %d faces (want %d / %d)"
                     % (len(bm.verts), len(bm.faces), n, n - 1))
    if sorted(tuple(v.co) for v in bm.verts) != sorted(keep_co):
        fails.append("surviving verts moved")
    bm.verts.index_update()
    if _degenerate_faces(bm):
        fails.append("degenerate faces left")
    bm.free()
    return fails, {}


def _case_cc_pick():
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.verts.ensure_lookup_table()
    co = np.array([v.co[:] for v in bm.verts])
    usable = np.ones(len(co), bool)
    bvh = BVHTree.FromBMesh(bm)
    cam_data = bpy.data.cameras.new("cc_cam")
    cam = bpy.data.objects.new("cc_cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (0.0, -10.0, 0.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.view_layer.update()
    W, H = 800, 600
    persp = cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),
                                   x=W, y=H) @ cam.matrix_world.inverted()
    px, front = cc.project_verts(co, persp, W, H)
    vis_p = cc.make_visibility_test(bvh, co, eye=Vector((0, -10, 0)))
    vis_o = cc.make_visibility_test(bvh, co, view_dir=Vector((0, 1, 0)),
                                    far=20.0)
    fails = []
    near = [i for i in range(len(co)) if co[i][1] < 0]
    far_ = [i for i in range(len(co)) if co[i][1] > 0]
    for i in near:
        got = cc.pick_vertex(px, front, usable, px[i], 5.0, vis_p)
        if got != i:
            fails.append("front vert %d: picked %d" % (i, got))
    for i in far_:
        if cc.pick_vertex(px, front, usable, px[i], 5.0, vis_p) != -1:
            fails.append("hidden back vert %d was picked" % i)
        if cc.pick_vertex(px, front, usable, px[i], 5.0) != i:
            fails.append("x-ray: back vert %d not picked" % i)
        if vis_o(i):
            fails.append("ortho: back vert %d counted visible" % i)
    if not all(vis_o(i) for i in near):
        fails.append("ortho: a front vert counted hidden")
    hidden = usable.copy()
    hidden[near[0]] = False
    if cc.pick_vertex(px, front, hidden, px[near[0]], 5.0, vis_p) == near[0]:
        fails.append("picked a hidden (H) vert")
    bm.free()
    return fails, {}


CLICK_COLLAPSE_CASES = [
    ("cc_nearest", _case_cc_nearest),
    ("cc_fan", _case_cc_fan),
    ("cc_pick", _case_cc_pick),
]


def run_tool_cases(results):
    for name, fn in TOOL_CASES + CLICK_COLLAPSE_CASES:
        wipe_scene()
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


def run_big_organic_case(results):
    wipe_scene()
    entry = {"case": "supports_big_organic"}
    try:
        bm = bmesh.new()
        _add_capsule(bm, (-50, 0, 130), (50, 0, 130), 45.0)
        _add_capsule(bm, (60, 0, 150), (95, 0, 185), 16.0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                _add_capsule(bm, (45 * sx, 28 * sy, 110),
                             (60 * sx, 38 * sy, 40), 12.0)
        _add_capsule(bm, (-60, 0, 140), (-100, 0, 95), 10.0)
        me = bpy.data.meshes.new("bigblob")
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new("bigblob", me)
        bpy.context.scene.collection.objects.link(ob)
        r = ob.modifiers.new("rm", 'REMESH')
        r.mode = 'VOXEL'
        r.voxel_size = 1.0
        fsw._apply_modifiers_inplace(ob)
        bpy.context.view_layer.update()
        dims = [round(d, 0) for d in ob.dimensions]
        t0 = time.time()
        rep = fsw.run_pipeline(ob, fsw.Params(),
                               collection=bpy.context.scene.collection)
        dt = time.time() - t0
        v = rep["validation"]
        ok = dt < 150.0 and rep["support_object"] is not None \
            and v.get("all_pass", False)
        entry.update({
            "ok": ok,
            "failures": [] if ok else [
                "time=%.0fs pass=%s sup=%s"
                % (dt, v.get("all_pass"), rep["support_object"])],
            "dims_mm": dims,
            "strategies": rep["strategies"],
            "all_pass": v.get("all_pass", False),
            "seconds": round(dt, 1),
        })
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry))
    sys.stdout.flush()


def _solid_box(name, x0, x1, y0, y1, z0, z1):
    bm = bmesh.new()
    add_box(bm, (x0 + x1) / 2, (y0 + y1) / 2, z0, z1, x1 - x0, y1 - y0)
    return obj_from_bm(bm, name)


def make_fused_box(barrel_off=(0.0, 0.0), barrel_r=3.0):
    tray = _solid_box("hinge_box", -30, 30, -20, 20, 0, 20)
    hole = bpy.data.meshes.new("h")
    bm = bmesh.new()
    add_box(bm, 0, 0, 2, 25, 56, 36)
    bm.to_mesh(hole)
    bm.free()
    hg.boolean(tray, hole, 'DIFFERENCE')
    axis_c = Vector((30, 0, 21.5))
    lid = bmesh.new()
    add_box(lid, -30, 0, -1.5, 1.5, 60, 38)
    lid_me = bpy.data.meshes.new("lid")
    lid.to_mesh(lid_me)
    lid.free()
    lid_me.transform(Matrix.Translation(axis_c)
                     @ Matrix.Rotation(math.radians(60), 4, 'Y'))
    hg.boolean(tray, lid_me, 'UNION')
    barrel_c = axis_c + Vector((barrel_off[0], 0, barrel_off[1]))
    hg.boolean(tray, hg._hull_mesh(hg.cylinder_points(
        barrel_c, Vector((0, 1, 0)), -12, 12, barrel_r, 48), "barrel"),
        'UNION')
    return tray, axis_c


def run_hinge_cases(results):
    for mode in ('PIP', 'SEPARATE'):
        entry = {"case": "hinge_fused_box_" + mode.lower()}
        try:
            wipe_scene()
            ob, axis_c = make_fused_box()
            pieces_before = int(hg._components(ob.data).max()) + 1
            t0 = time.time()
            fit = hg.fit_fake_hinge(ob, axis_c + Vector((0.4, 0, -0.3)),
                                    Vector((0, 1, 0)), 12.0, 3.2)
            fails = []
            if fit is None:
                raise RuntimeError("snap found no barrel")
            snap_err = (fit[0] - axis_c).length
            if snap_err > 0.3 or abs(fit[1] - 3.0) > 0.3:
                fails.append("snap off by %.2f mm, r=%.2f" % (snap_err, fit[1]))
            log, res = hg.build_knuckle_hinge(
                ob, fit[0], Vector((0, 1, 0)), 12.0, fit[1] * 1.05,
                {"pin_mode": mode, "pin_d": 2.4})
            if pieces_before != 1:
                fails.append("fixture not fused (%d pieces)" % pieces_before)
            if not res.get("ok"):
                fails.append("not ok: " + " / ".join(log))
            sw = res.get("swing", {})
            if not 54 <= sw.get("close_deg", 0) <= 63:
                fails.append("close_deg %s (want ~60)" % sw.get("close_deg"))
            if mode == 'SEPARATE' and res.get("pin") is None:
                fails.append("no pin object")
            entry.update({"ok": not fails, "failures": fails,
                          "snap_err_mm": round(snap_err, 3),
                          "swing": {k: v for k, v in sw.items()
                                    if isinstance(k, str)},
                          "seconds": round(time.time() - t0, 1)})
        except Exception as e:
            entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                          "traceback": traceback.format_exc()[-1800:]})
        results.append(entry)
        print("CASE_RESULT " + json.dumps(entry, default=str))
        sys.stdout.flush()

    entry = {"case": "hinge_offset_fake_barrel"}
    try:
        wipe_scene()
        ob, axis_c = make_fused_box(barrel_off=(-2.5, -2.0), barrel_r=4.5)
        bc = axis_c + Vector((-2.5, 0, -2.0))
        t0 = time.time()
        fit = hg.fit_fake_hinge(ob, bc, Vector((0, 1, 0)), 12.0, 4.7)
        log, res = hg.build_knuckle_hinge(
            ob, fit[0], Vector((0, 1, 0)), 12.0, fit[1] * 1.05,
            {"pin_d": 2.4, "knuckle_d": 7.0})
        fails = []
        f = res.get("fit") or {}
        err = (Vector(f["center"]) - axis_c).length if f else 99
        if not f or f["moved_mm"] < 1.0:
            fails.append("fit did not move the axis off the fake barrel")
        if err > 3.0:
            fails.append("fitted pivot %.2f mm from true pivot" % err)
        if not res.get("ok"):
            fails.append("not ok: " + " / ".join(log))
        if res.get("closes_to", 0) < 58:
            fails.append("closes_to %s (want ~60)" % res.get("closes_to"))
        if res.get("seat_gap", 99) > 0.6:
            fails.append("seat gap %.2f mm when shut" % res.get("seat_gap"))
        entry.update({"ok": not fails, "failures": fails,
                      "pivot_err_mm": round(err, 2),
                      "closes_to": res.get("closes_to"),
                      "seat_gap": res.get("seat_gap"),
                      "seconds": round(time.time() - t0, 1)})
    except Exception as e:
        entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                      "traceback": traceback.format_exc()[-1800:]})
    results.append(entry)
    print("CASE_RESULT " + json.dumps(entry, default=str))
    sys.stdout.flush()


def _ms_box(name, size, loc=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return _ms_obj(name, bm)


def _ms_cyl(name, radius, depth, loc=(0, 0, 0), axis='Z', segments=48):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segments,
                          radius1=radius, radius2=radius, depth=depth)
    if axis == 'X':
        bmesh.ops.rotate(bm, verts=bm.verts,
                         matrix=Matrix.Rotation(math.radians(90), 3, 'Y'))
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    return _ms_obj(name, bm)


def _ms_obj(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _ms_bool(ob, cutters, op='DIFFERENCE'):
    for i, c in enumerate(cutters):
        m = ob.modifiers.new("b%d" % i, 'BOOLEAN')
        m.operation = op
        m.solver = 'EXACT'
        m.object = c
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me
    for c in cutters:
        bpy.data.objects.remove(c)
    bpy.context.view_layer.update()
    return ob


def _ms_feats(res, kind=None, shape=None):
    return [f for _, fs in res["groups"] for f in fs
            if (kind is None or f["kind"] == kind)
            and (shape is None or f["shape"] == shape)]


def _ms_near(fails, what, got, want, tol=0.03):
    if got is None or abs(got - want) > tol:
        fails.append("%s = %s (want %s)" % (what, got, want))


def _case_ms_window_cube():
    ob = _ms_box("cube", (25, 25, 25))
    ob = _ms_bool(ob, [_ms_box("cx", (40, 14, 14)), _ms_box("cy", (14, 40, 14)),
                       _ms_box("cz", (14, 14, 40))])
    ob.rotation_euler = (0.0, math.radians(45.0), 0.0)
    ob.location = (212.8, 149.5, 14.85)
    bpy.context.view_layer.update()
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    out = res["outside"]
    fails = []
    diag = 25 * math.sqrt(2)
    for got, want, ax in zip(out["aabb"], (diag, 25, diag), "XYZ"):
        _ms_near(fails, "as-it-sits " + ax, got, want)
    if out["true"] is None:
        fails.append("no turned-straight size for a rotated cube")
    else:
        for got in out["true"]:
            _ms_near(fails, "turned-straight side", got, 25.0)
    holes = _ms_feats(res, "hole", "rect")
    if len(holes) != 6:
        fails.append("%d openings (want 6)" % len(holes))
    for f in holes:
        _ms_near(fails, "opening w", f["w"], 14.0)
        _ms_near(fails, "opening h", f["h"], 14.0)
        _ms_near(fails, "walls", f["walls"], 5.5)
        if not f["through"]:
            fails.append("an opening does not read as going through")
    if len(res["groups"]) != 1:
        fails.append("%d groups (want 1): %s"
                     % (len(res["groups"]), res["lines"]))
    return fails, {"lines": res["lines"]}


def _case_ms_plate():
    ob = _ms_box("plate", (40, 30, 5), (0, 0, 2.5))
    ob = _ms_bool(ob, [_ms_cyl("hole", 3.0, 20, (-10, 0, 0)),
                       _ms_box("pocket", (10, 8, 4), (8, 3, 5))])
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    fails = []
    for got, want in zip(res["outside"]["aabb"], (40, 30, 5)):
        _ms_near(fails, "outside", got, want)
    if res["outside"]["true"] is not None:
        fails.append("turned-straight size given for a straight part")
    feats = _ms_feats(res)
    rounds = [f for f in feats if f["shape"] == "round"]
    pockets = [f for f in feats if f["kind"] == "pocket"]
    if len(feats) != 2 or len(rounds) != 1 or len(pockets) != 1:
        fails.append("features: %s" % res["lines"])
    for f in rounds:
        _ms_near(fails, "hole Ø", f["w"], 6.0, 0.05)
        _ms_near(fails, "hole length", f["walls"], 5.0)
        if not f["through"]:
            fails.append("round hole not through")
    for f in pockets:
        _ms_near(fails, "pocket w", f["w"], 10.0)
        _ms_near(fails, "pocket h", f["h"], 8.0)
        _ms_near(fails, "pocket depth", f["depth"], 2.0)
    p = np.array([13.0, 3.0, 4.0]) - md.offset
    gap, wall = ms.probe_point(md, p, (-1.0, 0.0, 0.0))
    _ms_near(fails, "probe gap", gap, 10.0)
    _ms_near(fails, "probe wall", wall, 7.0)
    hov = ms.probe_hover(md, (8.0, 3.0, 4.0), (1.0, 0.0, 0.0), 1.0)
    if hov is None:
        fails.append("probe_hover missed the pocket wall")
    else:
        _ms_near(fails, "hover gap", hov["mm"][0], 10.0)
        _ms_near(fails, "hover wall", hov["mm"][1], 7.0)
    return fails, {"lines": res["lines"]}


def _case_ms_stepped():
    ob = _ms_box("block", (30, 30, 7.8), (0, 0, 3.9))
    ob = _ms_bool(ob, [_ms_box("seat", (16.6, 16.6, 5.6), (0, 0, 7.8)),
                       _ms_box("hole", (14, 14, 30))])
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    feats = _ms_feats(res)
    fails = []
    seats = [f for f in feats if f["kind"] == "pocket"]
    holes = [f for f in feats if f["kind"] == "hole"]
    if len(feats) != 2 or len(seats) != 1 or len(holes) != 1:
        fails.append("features: %s" % res["lines"])
    for f in seats:
        _ms_near(fails, "seat w", f["w"], 16.6)
        _ms_near(fails, "seat depth", f["depth"], 2.8)
        if "middle" not in f["note"]:
            fails.append("seat does not say it opens further in the middle")
    for f in holes:
        _ms_near(fails, "hole w", f["w"], 14.0)
        _ms_near(fails, "hole walls", f["walls"], 5.0)
        if not f["through"]:
            fails.append("hole not through")
    return fails, {"lines": res["lines"]}


def _case_ms_chamfer_post():
    ob = _ms_box("plate", (40, 30, 4), (0, 0, 2))
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=5.0,
                          radius2=6.0, depth=1.0)
    bmesh.ops.translate(bm, vec=Vector((10, 0, 3.5)), verts=bm.verts)
    sink = _ms_obj("sink", bm)
    ob = _ms_bool(ob, [_ms_cyl("hole", 5.0, 20, (10, 0, 0)), sink])
    ob = _ms_bool(ob, [_ms_cyl("post", 4.0, 8, (-10, 0, 6))], 'UNION')
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    fails = []
    posts = _ms_feats(res, "raised")
    holes = [f for f in _ms_feats(res) if f["kind"] != "raised"]
    if len(posts) != 1 or len(holes) != 1:
        fails.append("features: %s" % res["lines"])
    for f in posts:
        _ms_near(fails, "post Ø", f["w"], 8.0, 0.05)
        _ms_near(fails, "post height", f["depth"], 6.0)
    for f in holes:
        _ms_near(fails, "hole Ø", f["w"], 10.0, 0.06)
        if not f["through"]:
            fails.append("countersunk hole not through")
        if not f["mouth"] or abs(f["mouth"][0] - 12.0) > 0.06:
            fails.append("countersink mouth = %s (want 12)" % (f["mouth"],))
    return fails, {"lines": res["lines"]}


def _case_ms_drilled_ball():
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=15.0)
    ob = _ms_bool(_ms_obj("ball", bm), [_ms_cyl("drill", 3.0, 60, axis='X')])
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    fails = []
    if res["outside"]["true"] is not None:
        fails.append("turned-straight size given for a ball")
    feats = _ms_feats(res)
    if len(feats) != 1 or feats[0]["shape"] != "round":
        fails.append("features: %s" % res["lines"])
    for f in feats:
        _ms_near(fails, "hole Ø", f["w"], 6.0, 0.06)
        if not f["through"]:
            fails.append("drilled hole not through")
    return fails, {"lines": res["lines"]}


def _case_ms_slot():
    ob = _ms_box("block", (20, 30, 10), (0, 0, 5))
    ob = _ms_bool(ob, [_ms_box("slot", (6, 40, 8), (0, 0, 8))])
    md = ms.mesh_data_from_object(ob)
    res = ms.measure_mesh(md)
    gaps = _ms_feats(res, shape="gap")
    fails = []
    if len(gaps) != 1 or len(_ms_feats(res)) != 1:
        fails.append("features: %s" % res["lines"])
    for f in gaps:
        _ms_near(fails, "slot width", f["w"], 6.0)
    return fails, {"lines": res["lines"]}


def _ms_select(ob, verts=(), polys=()):
    me = ob.data
    for v in me.vertices:
        v.select = v.index in verts
    for e in me.edges:
        e.select = False
    for p in me.polygons:
        p.select = p.index in polys
        if p.select:
            for vi in p.vertices:
                me.vertices[vi].select = True


def _case_ms_selection():
    fails = []
    ob = _ms_box("box", (30, 20, 10), (100, 50, 5))
    me = ob.data
    co = [tuple(round(c) for c in v.co) for v in me.vertices]
    a = co.index((85, 40, 0))
    b = co.index((115, 60, 10))
    _ms_select(ob, verts=(a, b))
    lines, segs, labels = ms.measure_selection(ob)
    want = math.sqrt(30 ** 2 + 20 ** 2 + 10 ** 2)
    if "Distance: %s mm" % ms.fmt(want) not in lines:
        fails.append("2 points: %s" % lines)
    top = [p.index for p in me.polygons if p.normal.z > 0.9]
    bot = [p.index for p in me.polygons if p.normal.z < -0.9]
    _ms_select(ob, polys=top + bot)
    lines, segs, labels = ms.measure_selection(ob)
    if "Distance apart: 10.0 mm" not in lines:
        fails.append("2 faces: %s" % lines)
    side = [p.index for p in me.polygons if p.normal.x > 0.9]
    _ms_select(ob, polys=top + side)
    lines, segs, labels = ms.measure_selection(ob)
    if "Angle between them: 90.0°" not in lines:
        fails.append("2 angled faces: %s" % lines)
    wipe_scene()
    ob = _ms_box("plate", (40, 30, 5), (0, 0, 2.5))
    ob = _ms_bool(ob, [_ms_box("pocket", (10, 8, 4), (8, 3, 5))])
    me = ob.data
    wall = [p.index for p in me.polygons
            if p.normal.x < -0.9 and abs(p.center.x - 13.0) < 0.01]
    _ms_select(ob, polys=wall)
    lines, segs, labels = ms.measure_selection(ob)
    for want in ("Size: 8.0 × 2.0 mm", "Facing surface: 10.0 mm away",
                 "Material behind: 7.0 mm thick"):
        if want not in lines:
            fails.append("1 face: missing '%s' in %s" % (want, lines))
    _ms_select(ob)
    try:
        ms.measure_selection(ob)
        fails.append("empty selection did not raise")
    except ValueError:
        pass
    return fails, {}


def _case_ms_units_text():
    fails = []
    for x, want in ((14.0, "14.0"), (13.954, "13.95"), (0.5, "0.5"),
                    (5.996, "6.0")):
        if ms.fmt(x) != want:
            fails.append("fmt(%s) = %s (want %s)" % (x, ms.fmt(x), want))
    S = bpy.context.scene
    us = S.unit_settings
    keep = (us.system, us.scale_length)
    for system, scale, want in (('METRIC', 1.0, 1.0), ('METRIC', 0.001, 1.0),
                                ('METRIC', 0.01, 10.0), ('NONE', 0.001, 1.0)):
        us.system, us.scale_length = system, scale
        if abs(ms.mm_per_unit(S) - want) > 1e-9:
            fails.append("mm_per_unit(%s, %s) = %s" % (system, scale,
                                                       ms.mm_per_unit(S)))
    us.system, us.scale_length = keep
    ang = np.linspace(0, 2 * math.pi, 33)[:-1]
    circle = np.c_[np.cos(ang), np.sin(ang)] * 4.0
    a6 = np.linspace(0, 2 * math.pi, 7)[:-1]
    hexa = np.c_[np.cos(a6), np.sin(a6)] * 5.0
    rect = np.array([[0, 0], [12, 0], [12, 5], [0, 5]], float)
    ell = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], float)
    for name, P, kind, w in (("circle", circle, "round", 8.0),
                             ("hexagon", hexa, "poly", 10.0),
                             ("rectangle", rect, "rect", 12.0),
                             ("L shape", ell, "shape", 10.0)):
        sh = ms.classify_shape(P)
        if sh["kind"] != kind or abs(sh["w"] - w) > 0.02:
            fails.append("%s read as %s, w %.3f" % (name, sh["kind"], sh["w"]))
    sh = ms.classify_shape(hexa)
    if abs(sh["h"] - 5.0 * math.sqrt(3)) > 0.02:
        fails.append("hexagon across flats = %.3f" % sh["h"])
    return fails, {}


MEASURE_CASES = [
    ("measure_window_cube", _case_ms_window_cube),
    ("measure_plate", _case_ms_plate),
    ("measure_stepped", _case_ms_stepped),
    ("measure_chamfer_post", _case_ms_chamfer_post),
    ("measure_drilled_ball", _case_ms_drilled_ball),
    ("measure_slot", _case_ms_slot),
    ("measure_selection", _case_ms_selection),
    ("measure_units_text", _case_ms_units_text),
]


def run_measure_cases(results):
    for name, fn in MEASURE_CASES:
        wipe_scene()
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    if os.environ.get("VC_ONLY") == "hinge":
        run_hinge_cases(results)
    elif os.environ.get("VC_ONLY") == "tools":
        run_tool_cases(results)
    elif os.environ.get("VC_ONLY") == "color":
        run_color_shell_case(results)
    elif os.environ.get("VC_ONLY") == "measure":
        run_measure_cases(results)
    elif os.environ.get("VC_ONLY") == "split":
        run_split_cases(results)
    elif os.environ.get("VC_ONLY") == "fins":
        run_fin_cases(results)
    elif os.environ.get("VC_ONLY") == "wiggle":
        run_wiggle_cases(results)
    elif os.environ.get("VC_ONLY") == "quick":
        run_quick_cases(results)
    elif os.environ.get("VC_ONLY") == "supports":
        for run in (run_support_cases, run_scale_guard_case, run_dense_proxy_case, run_pins_case,
                    run_heatmap_case, run_inverted_normals_case, run_clear_cases):
            run(results)
    elif os.environ.get("VC_ONLY") == "mesh":
        for run in (run_flatten_case, run_line_shape_cases, run_bevel_case, run_detection_cases,
                    run_quad_convert_case, run_big_organic_case):
            run(results)
    else:
        _run_all(results)
    _finish(results)


def run_split_cases(results):
    cases = _load("vibecut_autosplit_cases", os.path.join(HERE, "autosplit_cases.py"))
    cases.run(results)


def run_fin_cases(results):
    cases = _load("vibecut_fin_cases", os.path.join(HERE, "fin_cases.py"))
    cases.run(results)


def run_wiggle_cases(results):
    cases = _load("vibecut_wiggle_cases", os.path.join(HERE, "wiggle_cases.py"))
    cases.run(results)


def run_quick_cases(results):
    cases = _load("vibecut_quick_cases", os.path.join(HERE, "quick_cases.py"))
    cases.run(results)


def _run_all(results):
    run_split_cases(results)
    run_support_cases(results)
    run_flatten_case(results)
    run_line_shape_cases(results)
    run_bevel_case(results)
    run_detection_cases(results)
    run_quad_convert_case(results)
    run_scale_guard_case(results)
    run_dense_proxy_case(results)
    run_pins_case(results)
    run_heatmap_case(results)
    run_color_shell_case(results)
    run_inverted_normals_case(results)
    run_clear_cases(results)
    run_tool_cases(results)
    run_measure_cases(results)
    run_big_organic_case(results)
    run_hinge_cases(results)
    run_fin_cases(results)
    run_wiggle_cases(results)
    run_quick_cases(results)


def _finish(results):
    n_ok = sum(1 for r in results if r["ok"])
    suite = {"passed": n_ok, "total": len(results),
             "all_green": n_ok == len(results)}
    print("SUITE_RESULT " + json.dumps(suite))
    sys.stdout.flush()
    sys.exit(0 if suite["all_green"] else 1)


main()
