import json
import math
import os
import shutil
import sys
import time
import traceback

import bpy
import bmesh
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "vibecut")
OUT_DIR = os.path.join(HERE, "output")
sys.path.insert(0, PKG)
import tools as tl
import wigglejoint as wj
import wiggle as wg
sys.path.remove(PKG)


def _wipe():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    wg._seen.clear()


def blob(name, balls, flat=True, voxel=0.8):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    P = np.array([v.co for v in bm.verts])
    T = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    V = np.concatenate([P * np.array(q[3:]) + np.array(q[:3]) for q in balls])
    F = np.concatenate([T + i * len(P) for i in range(len(balls))])
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new("r", 'REMESH')
    m.mode, m.voxel_size = 'VOXEL', voxel
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.clear()
    o.data = me
    bpy.context.view_layer.update()
    if flat:
        low = min(v.co.z for v in me.vertices)
        if low < 0:
            tl.flat_bottom(o, -low)
    bpy.context.view_layer.objects.active = o
    return o


def cow(flat=True):
    B = [(x, 0, 13, 14, 17, 17) for x in range(-34, 38, 6)]
    B += [(-52, 0, 15, 17, 17, 18), (-66, 0, 11, 8, 10, 9)]
    for s in (-1, 1):
        B += [(-34, s * 20, 5, 7, 9, 7), (-36, s * 27, 4, 5, 5, 5), (32, s * 20, 5, 8, 9, 7),
              (33, s * 28, 4, 5, 5, 5), (-48, s * 17, 24, 4, 6, 4)]
    B += [(44 + i * 4, 0, 14 - i * 1.2, 3.2, 3.2, 3.2) for i in range(9)] + [(80, 0, 5, 7, 5, 5)]
    return blob("cow", B, flat)


def snake():
    B = []
    for i in range(60):
        t = i / 59
        r = 11 * (1 - 0.6 * max(0, (t - .6) / .4))
        B.append((t * 220 - 110, 28 * math.sin(t * 2.5 * math.pi), r * .75, r, r, r))
    return blob("snake", B + [(-114, -2, 9, 16, 13, 10)])


def bar(sx=120, sy=30, sz=20, name="bar"):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation((0, 0, sz / 2)) @ Matrix.Diagonal((sx, sy, sz, 1)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = o
    return o


def _judge(rep, n, bend, fails, who, space=0.4, on_bed=True):
    J = rep["joints"]
    if len(J) != n or rep["links"] != rep["before"] + n:
        fails.append("%s: %d joints of %d work, %d links" % (who, len(J), n, rep["links"]))
    if rep["holes"]:
        fails.append("%s: %d open edges" % (who, rep["holes"]))
    if J and min(min(j["bend"]) for j in J) < bend:
        fails.append("%s: bends only %s" % (who, [j["bend"] for j in J]))
    if any(not j["held"] for j in J):
        fails.append("%s: a ball slips out" % who)
    if any(abs(j["space"] - space) > 0.06 for j in J):
        fails.append("%s: space %s" % (who, [round(j["space"], 3) for j in J]))
    if on_bed and any(not j["on_bed"] for j in J):
        fails.append("%s: a ball starts in the air" % who)


def case_shapes():
    fails, info, S = [], {}, bpy.context.scene
    for who, make in (("bar", bar), ("cow", cow), ("snake", snake)):
        for shape in ('STRAIGHT', 'VEE'):
            _wipe()
            S.vibecut_wg_shape = shape
            ob = make()
            obs, asked = wg.place(ob, S)
            if len(obs) != asked or not obs:
                fails.append("%s %s: %d of %d placed" % (who, shape, len(obs), asked))
            made, rep = wg.cut(ob, S)
            _judge(rep, len(obs), 13, fails, who + " " + shape)
            info[who + " " + shape] = dict(n=len(obs), bend=[round(min(j["bend"]), 1) for j in rep["joints"]],
                                          R=[round(j["R"], 1) for j in rep["joints"]])
            a, t = tl.world_triangles(ob)
            b, u = tl.world_triangles(made)
            if abs(b[:, 2].min() - a[:, 2].min()) > 1e-3 or not 0.5 < tl._volume(b, u) / tl._volume(a, t) < 0.99:
                fails.append("%s: the model changed" % who)
    S.vibecut_wg_shape = 'STRAIGHT'
    return fails, info


def case_round_belly():
    fails, S = [], bpy.context.scene
    _wipe()
    ob = blob("tube", [(x, 0, 16, 16, 16, 16) for x in range(-60, 61, 6)], flat=False)
    obs, asked = wg.place(ob, S, 2)
    text = " ".join(wg.placed_text(wg._seen["model"], obs, asked, S))
    if "Flat Bottom" not in text:
        fails.append("not told about the round belly: " + text)
    made, rep = wg.cut(ob, S)
    _judge(rep, 2, 13, fails, "tube", on_bed=False)
    wg.back(ob, S, forget=True)
    tl.flat_bottom(ob, 3.0)
    wg.place(ob, S, 2)
    _made, rep = wg.cut(ob, S)
    _judge(rep, 2, 13, fails, "flat tube")
    return fails, {}


def case_hand():
    fails, S = [], bpy.context.scene
    _wipe()
    ob = cow()
    a = wg.add_at(ob, S, 5.0, 3.0)
    if a is None or abs(a.location.y) > 1.5:
        return ["click: no joint, or not in the middle"], {}
    if wg.at_spot(ob, S, 5.0, 10.0) != a or wg.at_spot(ob, S, 40.0, 0.0) is not None:
        fails.append("at_spot finds the wrong one")
    if wg.add_at(ob, S, 70.0, 0.0) is not None:
        fails.append("a joint in the thin tail")
    a.location.x -= 12
    bpy.context.view_layer.update()
    if wg.refit(ob, S) or abs(wg.read_back(a, S)[0]["x"] - a.location.x) > 1e-3:
        fails.append("moved joint not followed")
    R = json.loads(a[wg.JOINT])["n"]["R"]
    a.scale = (0.7, 0.7, 0.7)
    bpy.context.view_layer.update()
    wg.refit(ob, S)
    R2 = json.loads(a[wg.JOINT])["n"]["R"]
    if abs(R2 / R - 0.7) > 0.06 or abs(a.scale.x - 1) > 1e-4:
        fails.append("scaled joint: %.2f -> %.2f" % (R, R2))
    yaw = json.loads(a[wg.JOINT])["yaw"]
    wg.refit(ob, S, turn=True)
    if abs(abs(math.remainder(json.loads(a[wg.JOINT])["yaw"] - yaw, 2 * math.pi)) - math.pi) > 1e-3:
        fails.append("not turned round")
    S.vibecut_wg_clear = 0.6
    if abs(json.loads(a[wg.JOINT])["n"]["clear"] - 0.6) > 1e-6:
        fails.append("setting did not reach the joint")
    _m, rep = wg.cut(ob, S)
    _judge(rep, 1, 12, fails, "by hand", space=0.6)
    wg.back(ob, S)
    S.vibecut_wg_clear = 0.4
    near = wg.add_at(ob, S, a.location.x + 5, 0.0)
    try:
        wg.cut(ob, S)
        fails.append("cut with two joints in each other")
    except RuntimeError as e:
        if "run into each other" not in str(e):
            fails.append("wrong message: %s" % e)
    wg._drop(near)
    a.location.x = 70
    bpy.context.view_layer.update()
    try:
        wg.cut(ob, S)
        fails.append("cut with a joint that does not fit")
    except RuntimeError as e:
        if "Too little material" not in str(e):
            fails.append("wrong message: %s" % e)
    return fails, {}


def case_buttons():
    fails, S = [], bpy.context.scene
    _wipe()
    ob = cow()
    ob.data.materials.append(bpy.data.materials.new("white"))
    ob.data.materials.append(bpy.data.materials.new("black"))
    for p in ob.data.polygons:
        p.material_index = int(p.center.x > 10)
    ob.data.attributes.new("mine", 'FLOAT_COLOR', 'CORNER')
    ob.location, ob.rotation_euler = (30, -12, 0), (0, 0, 0.7)
    bpy.context.view_layer.update()
    n0 = len(ob.data.vertices)
    ob.select_set(True)
    bpy.ops.vibecut.wiggle_place()
    n = len(wg.joints_of(ob))
    S.vibecut_wg_count = n - 1
    if len(wg.joints_of(ob)) != n - 1:
        fails.append("the slider did not change the number")
    if set(tl.export_candidates(bpy.context)) - {ob}:
        fails.append("a joint would be exported")
    bpy.ops.vibecut.wiggle_cut()
    made = wg.result_of(ob)
    if made is None:
        return fails + ["no result: " + S.vibecut_wg_status], {}
    if ob.visible_get() or not made.visible_get() or len(ob.data.vertices) != n0:
        fails.append("the original was touched, or both show")
    if [m.name for m in made.data.materials][:2] != ["white", "black"] or "mine" not in made.data.attributes:
        fails.append("colours lost")
    S.vibecut_wg_share = 80
    pre = wg.preview_of(ob)
    if pre is None or made.visible_get():
        return fails + ["no preview"], {}
    a, b = tl.world_triangles(made)[0], tl.world_triangles(pre)[0]
    far = float(np.linalg.norm(a - b, axis=1).max())
    if far < 5:
        fails.append("the preview hardly moves: %.1f" % far)
    seg = np.empty(len(a), np.int32)
    made.data.attributes[wg.SEG].data.foreach_get("value", seg)
    T = tl.world_triangles(pre)[1]
    from mathutils.bvhtree import BVHTree
    trees = [BVHTree.FromPolygons(b.tolist(), T[seg[T[:, 0]] == k].tolist()) for k in range(seg.max() + 1)]
    if any(trees[i].overlap(trees[k]) for i in range(len(trees)) for k in range(i)):
        fails.append("links run into each other when bent")
    for o in bpy.context.selected_objects:
        o.select_set(False)
    if tl.export_candidates(bpy.context) != [made]:
        fails.append("bent: would export %s" % tl.export_candidates(bpy.context))
    out = os.path.join(OUT_DIR, "wiggle_stl")
    shutil.rmtree(out, ignore_errors=True)
    files = tl.export_stls([made], out, S, True, True)
    if len(files) != 1 or files[0]["open_edges"]:
        fails.append("export: %d files, %d open edges" % (len(files), files[0]["open_edges"]))
    S.vibecut_wg_share = 0
    if wg.preview_of(ob) or not made.visible_get():
        fails.append("preview stays at 0")
    tl.print_layout([made], S)
    z = made.matrix_world.to_3x3().col[2]
    if z.z < 0.9999:
        fails.append("Print Layout turned it over")
    tl.layout_back()
    bpy.context.view_layer.objects.active = made
    bpy.ops.vibecut.wiggle_back()
    if wg.result_of(ob) or not ob.visible_get() or not all(o.visible_get() for o in wg.joints_of(ob)):
        fails.append("not back to one piece")
    bpy.ops.vibecut.wiggle_clear()
    if wg.joints_of(ob):
        fails.append("joints left")
    if any(s.name.startswith("vc_") for s in bpy.data.scenes) or any(
            m.name.startswith("vc_") for m in bpy.data.meshes):
        fails.append("something left behind")
    return fails, {"moves_mm": round(far, 1)}


def case_awkward():
    fails, S = [], bpy.context.scene

    def cut_text(ob, n, who):
        try:
            obs, _ = wg.place(ob, S, n)
            _o, rep = wg.cut(ob, S)
            _judge(rep, n, 13, fails, who)
        except RuntimeError as e:
            fails.append("%s: %s" % (who, e))
    _wipe()
    ob = bar(name="soup")
    me = ob.data
    P = [tuple(me.vertices[i].co) for p in me.polygons for i in p.vertices]
    raw = bpy.data.meshes.new("soup")
    raw.from_pydata(P, [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(me.polygons))])
    ob.data = raw
    cut_text(ob, 2, "corners not shared")
    _wipe()
    ob = bar(name="inside out")
    ob.data.flip_normals()
    cut_text(ob, 2, "inside out")
    _wipe()
    ob = bar(name="two bodies")
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation((-55, 0, 20)) @ Matrix.Diagonal((16, 16, 16, 1)))
    bm.to_mesh(ob.data)
    bm.free()
    cut_text(ob, 2, "two bodies")
    _wipe()
    ob = bar(name="open")
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[max(bm.faces, key=lambda f: f.calc_center_median().z)], context='FACES_ONLY')
    bm.to_mesh(ob.data)
    bm.free()
    ob.select_set(True)
    wg.add_at(ob, S, 0, 0)
    bpy.ops.vibecut.wiggle_place()
    if wg.joints_of(ob):
        bpy.ops.vibecut.wiggle_cut()
        if "Prep New Model" not in S.vibecut_wg_status or wg.result_of(ob):
            fails.append("open mesh: " + S.vibecut_wg_status)
    _wipe()
    ob = bar(12, 4, 3, "tiny")
    ob.select_set(True)
    bpy.ops.vibecut.wiggle_place()
    if wg.joints_of(ob) or "No place" not in S.vibecut_wg_status:
        fails.append("tiny: " + S.vibecut_wg_status)
    _wipe()
    ob = bar(name="metres")
    ob.scale = (0.001,) * 3
    S.unit_settings.scale_length, bpy.context.view_layer.objects.active = 1.0, ob
    S.unit_settings.system = 'METRIC'
    S.unit_settings.scale_length = 0.01
    ob.scale = (0.1,) * 3
    cut_text(ob, 2, "centimetres")
    S.unit_settings.scale_length = 1.0
    return fails, {}


CASES = [("wiggle_shapes", case_shapes), ("wiggle_round_belly", case_round_belly), ("wiggle_hand", case_hand),
         ("wiggle_buttons", case_buttons), ("wiggle_awkward", case_awkward)]


def run(results):
    tools_here = not hasattr(bpy.types.Scene, "vibecut_tools")
    if tools_here:
        tl.register_props()
        tl.register()
    wg.register_props()
    wg.register()
    only = os.environ.get("VC_CASE")
    try:
        for name, case in CASES:
            if only and name not in only.split(","):
                continue
            t0 = time.time()
            entry = {"case": name}
            try:
                fails, info = case()
                entry.update({"ok": not fails, "failures": fails, "info": info})
            except Exception as e:
                entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                              "traceback": traceback.format_exc()[-1800:]})
            entry["seconds"] = round(time.time() - t0, 1)
            results.append(entry)
            print("CASE_RESULT " + json.dumps(entry, default=str))
            sys.stdout.flush()
    finally:
        wg.unregister()
        wg.unregister_props()
        if tools_here:
            tl.unregister()
            tl.unregister_props()
        _wipe()
