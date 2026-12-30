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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "vibecut")
OUT_DIR = os.path.join(HERE, "output")
sys.path.insert(0, PKG)
import finshape as fs
import tools as tl
import fins as fn
sys.path.remove(PKG)


def _wipe():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def _box(bm, x, y, z, sx, sy, sz):
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, y, z + sz * 0.5))
                          @ Matrix.Diagonal((sx, sy, sz, 1)))


def _joined(name, *shapes):
    obs = []
    for add in shapes:
        bm = bmesh.new()
        add(bm)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        obs.append(o)
    a = obs[0]
    for b in obs[1:]:
        m = a.modifiers.new("u", 'BOOLEAN')
        m.operation, m.object, m.solver = 'UNION', b, 'EXACT'
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(a.evaluated_get(dg))
    a.modifiers.clear()
    a.data = me
    for b in obs[1:]:
        bpy.data.objects.remove(b)
    return a


def _table(name="table"):
    return _joined(name, lambda bm: _box(bm, 0, 0, 0, 10, 24, 20.5), lambda bm: _box(bm, 0, 0, 20, 40, 24, 4))


def _shelf(name="shelf"):
    return _joined(name, lambda bm: _box(bm, 0, 0, 0, 90, 90, 5), lambda bm: _box(bm, -20, 0, 4, 10, 24, 22),
                   lambda bm: _box(bm, -4, 0, 25, 42, 24, 4))


def _ball(name="ball"):
    return _joined(name, lambda bm: bmesh.ops.create_uvsphere(
        bm, u_segments=64, v_segments=32, radius=14.0, matrix=Matrix.Translation((0, 0, 14.0))))


def _arrays(ob):
    bpy.context.view_layer.update()
    return tl.world_triangles(ob, bpy.context.evaluated_depsgraph_get())


def _check_fins(tag, V, T, r, o, fails, air_left=0.0):
    FV, FT = r["V"], r["T"]
    if not len(FT):
        fails.append("%s: no fins" % tag)
        return {}
    if tl._open_edge_count(FT):
        fails.append("%s: the fins are not closed" % tag)
    if tl._volume(FV, FT) <= 0:
        fails.append("%s: the fins are inside out" % tag)
    if FV[:, 2].min() < -1e-6:
        fails.append("%s: a fin goes below the bed (%.3f)" % (tag, FV[:, 2].min()))
    wall = np.concatenate([np.full(n, k != "nub") for k, n in r["kinds"]])
    tree = BVHTree.FromPolygons(V.tolist(), T.tolist())
    hit = tree.overlap(BVHTree.FromPolygons(FV.tolist(), FT[wall].tolist()))
    if hit:
        fails.append("%s: a fin runs into the piece (%d places)" % (tag, len(hit)))
    pts = FV[np.unique(FT[wall])]
    gap = min(tree.find_nearest(Vector(p))[3] for p in pts)
    if gap < 0.05:
        fails.append("%s: a fin comes as close as %.3f mm" % (tag, gap))
    cols = fs.Columns(V, T, 0.2), fs.Columns(FV, FT, 0.2)
    if len(fs.floating(cols[1], o["layer"], others=cols[:1])):
        fails.append("%s: part of a fin starts in the air" % tag)
    x, y, z, far = fs.in_the_air(V, T, FV, FT, o)
    _x, _y, _z, bare = fs.in_the_air(V, T, None, None, o)
    left = float((far > o["reach"] + 1.1).sum()) * 0.25
    before = float((bare > o["reach"] + 1.1).sum()) * 0.25
    if left > air_left or (before and before <= left):
        fails.append("%s: %.1f mm2 still hang in the air (%.1f before)" % (tag, left, before))
    return dict(fins=r["fins"], nubs=r["nubs"], gap=round(gap, 3), air=[before, left], on_piece=r["on_model"])


def _case_shapes():
    fails, info = [], {}
    _wipe()
    o = dict(fs.DEFAULTS)
    for make in (_table, _ball, _shelf):
        ob = make()
        V, T = _arrays(ob)
        r = fs.build(V, T, o)
        info[ob.name] = _check_fins(ob.name, V, T, r, o, fails)
    if info["table"].get("on_piece"):
        fails.append("table: fins stand on the piece though the bed is free")
    if not info["shelf"].get("on_piece"):
        fails.append("shelf: no fin on the piece")
    V, T = _arrays(bpy.data.objects["shelf"])
    r = fs.build(V, T, dict(on_model=False))
    if r["on_model"]:
        fails.append("on_model off, and still fins on the piece")
    bm = bmesh.new()
    _box(bm, 0, 0, 0, 20, 20, 20)
    me = bpy.data.meshes.new("cube")
    bm.to_mesh(me)
    cube = bpy.data.objects.new("cube", me)
    bpy.context.scene.collection.objects.link(cube)
    r = fs.build(*_arrays(cube))
    if r["fins"] or len(r["T"]):
        fails.append("a cube on the bed got %d fins" % r["fins"])
    V, T = _arrays(bpy.data.objects["table"])
    r = fs.build(V, T, dict(nub_step=0.0))
    if r["nubs"] or any(k == "nub" for k, _n in r["kinds"]):
        fails.append("Grip Dots 0 still makes dots")
    top = [float(fs.build(V, T, dict(layer=h, nub_step=0.0))["V"][:, 2].max()) for h in (0.12, 0.28)]
    info["top"] = [round(t, 3) for t in top]
    if abs(top[0] - (20 - 0.12)) > 0.02 or abs(top[1] - (20 - 0.28)) > 0.02:
        fails.append("the fin does not stop one layer below the plate: %s" % top)
    return fails, info


def _stl(path):
    d = np.fromfile(path, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return d["v"].astype(np.float64)


def _case_buttons():
    fails, info = [], {}
    _wipe()
    S, ctx = bpy.context.scene, bpy.context
    table, ball = _table(), _ball()
    bm = bmesh.new()
    _box(bm, 0, 0, 0, 20, 20, 20)
    me = bpy.data.meshes.new("cube")
    bm.to_mesh(me)
    cube = bpy.data.objects.new("cube", me)
    S.collection.objects.link(cube)
    dg = ctx.evaluated_depsgraph_get()
    if fn.read_piece(table, S, dg)["holes"]:
        fails.append("a closed piece is called not watertight")
    bm = bmesh.new()
    bm.from_mesh(cube.data)
    bm.faces.ensure_lookup_table()
    bm.faces.remove(bm.faces[0])
    me = bpy.data.meshes.new("open")
    bm.to_mesh(me)
    lid = bpy.data.objects.new("open", me)
    S.collection.objects.link(lid)
    ctx.view_layer.update()
    if not fn.read_piece(lid, S, ctx.evaluated_depsgraph_get())["holes"]:
        fails.append("a box without a lid passes for watertight")
    bpy.data.objects.remove(lid)
    table.scale = (-1.0, 1.0, 1.0)
    table.location, ball.location, cube.location = (100, 5, 30), (0, 0, 9), (-60, 0, 0)
    ball.scale = (0.8, 0.8, 0.8)
    obs = [table, ball, cube]
    ctx.view_layer.update()
    was = {o.name: np.array(o.matrix_world) for o in obs}
    for o in ctx.view_layer.objects:
        o.select_set(False)
    S.vibecut_tools.layout_turn = False
    bpy.ops.vibecut.print_layout()
    if bpy.ops.vibecut.fins_add() != {'FINISHED'}:
        fails.append("Add Fin Supports did not finish")
    info["status"] = S.vibecut_tools.status
    if "brim" in S.vibecut_tools.status:
        fails.append("pieces that stand well are told to take a brim")
    ball_only = fn.read_piece(ball, S, ctx.evaluated_depsgraph_get())
    if fn.stands_on(ball_only, dict(V=np.zeros((0, 3)), T=[])) > 5.0 or not 300 < fn.stands_on(
            fn.read_piece(cube, S, ctx.evaluated_depsgraph_get()), dict(V=np.zeros((0, 3)), T=[])) < 401:
        fails.append("stands_on is wrong")
    if "supports OFF" not in S.vibecut_tools.status or "on 2 of 3 pieces" not in S.vibecut_tools.status:
        fails.append("status: %s" % S.vibecut_tools.status)
    n = [len(tl.fins_of(o)) for o in obs]
    if n != [1, 1, 0]:
        fails.append("fin objects per piece: %s" % n)
    if sorted(o.name for o in tl.layout_candidates(ctx)) != ["ball", "cube", "table"]:
        fails.append("fins count as pieces")
    dg = ctx.evaluated_depsgraph_get()
    boxes = {}
    for o in obs:
        co, tri = tl.with_fins(o, *tl.world_triangles(o, dg), dg)
        boxes[o.name] = co.min(0), co.max(0)
        if abs(co[:, 2].min()) > 1e-3:
            fails.append("%s with fins does not stand on the bed" % o.name)
        for f in tl.fins_of(o):
            c2, t2 = tl.world_triangles(f, dg)
            if tl._volume(c2, t2) <= 0:
                fails.append("the fins of %s are inside out" % o.name)
            c1, t1 = tl.world_triangles(o, dg)
            r = dict(V=c2, T=t2)
            x, y, z, far = fs.in_the_air(c1, t1, r["V"], r["T"])
            if (far > 4.6).sum() * 0.25 > 0:
                fails.append("%s: %d spots in the air in the scene" % (o.name, (far > 4.6).sum()))
    for a in boxes:
        for b in boxes:
            if a < b:
                apart = np.maximum(boxes[a][0] - boxes[b][1], boxes[b][0] - boxes[a][1])[:2].max()
                if apart < S.vibecut_tools.layout_gap - 0.01:
                    fails.append("%s and %s are %.2f apart with fins" % (a, b, apart))
    folder = os.path.join(OUT_DIR, "fins")
    shutil.rmtree(folder, ignore_errors=True)
    out = tl.export_stls(tl.export_candidates(ctx), folder, S)
    by = {d["name"]: d for d in out}
    if sorted(by) != ["ball", "cube", "table"]:
        fails.append("files: %s" % sorted(by))
    else:
        for o in (table, ball):
            v = _stl(by[o.name]["file"])
            want = len(o.data.loop_triangles) + sum(len(f.data.polygons) for f in tl.fins_of(o))
            size = boxes[o.name][1] - boxes[o.name][0]
            if len(v) != want or np.abs(v.reshape(-1, 3).max(0) - v.reshape(-1, 3).min(0) - size).max() > 0.01:
                fails.append("%s.stl: %d triangles, want %d" % (o.name, len(v), want))
            if by[o.name]["note"]:
                fails.append("%s: note %s" % (o.name, by[o.name]["note"]))
    lay = table.matrix_world.copy()
    table.matrix_world = lay @ Matrix.Rotation(0.3, 4, 'X')
    out = tl.export_stls([table], folder, S)
    if "turned" not in out[0]["note"]:
        fails.append("a piece turned after its fins were made is not named")
    table.matrix_world = lay
    ctx.view_layer.update()
    shutil.rmtree(folder, ignore_errors=True)
    bpy.ops.vibecut.fins_add()
    if [len(tl.fins_of(o)) for o in obs] != [1, 1, 0]:
        fails.append("a second run left two sets of fins")
    bpy.ops.vibecut.fins_remove()
    if any(tl.fins_of(o) for o in obs) or bpy.data.collections.get(fn.COLL):
        fails.append("Remove Fins left some")
    bpy.ops.vibecut.fins_add()
    tl.layout_back()
    ctx.view_layer.update()
    if any(tl.fins_of(o) for o in obs):
        fails.append("Back to Assembled left the fins")
    if any(np.abs(np.array(o.matrix_world) - was[o.name]).max() > 1e-4 for o in obs):
        fails.append("the pieces are not back where they stood")
    S.vibecut_tools.layout_turn = True
    bpy.ops.vibecut.fins_add()
    tl.print_layout(obs, S)
    if any(tl.fins_of(o) for o in obs):
        fails.append("a piece was turned over and kept its old fins")
    left = [m.name for m in bpy.data.meshes if m.name.endswith("fins") and m.users == 0]
    if left:
        fails.append("meshes left behind: %s" % left)
    tl.layout_back()
    return fails, info


def _case_job():
    fails, info = [], {}
    _wipe()
    S, ctx = bpy.context.scene, bpy.context
    obs = [_table(), _ball()]
    ctx.view_layer.update()
    dg = ctx.evaluated_depsgraph_get()
    items = [fn.read_piece(o, S, dg) for o in obs]
    a = fn.FinJob(items, fn.options(S), thread=False)
    b = fn.FinJob(items, fn.options(S))
    b.finish()
    if a.error or b.error or [len(r["T"]) for r in a.done] != [len(r["T"]) for r in b.done]:
        fails.append("the thread gives other fins: %s %s" % (a.error, b.error))
    c = fn.FinJob(items * 20, fn.options(S))
    time.sleep(0.05)
    c.stop = True
    t0 = time.time()
    c.finish()
    info["stop_s"] = round(time.time() - t0, 2)
    if c.error or len(c.done) >= 40 or info["stop_s"] > 5:
        fails.append("Esc: %d of 40 done, %.1f s, %s" % (len(c.done), info["stop_s"], c.error))
    return fails, info


CASES = (("fins_shapes", _case_shapes), ("fins_buttons", _case_buttons), ("fins_job", _case_job))


def run(results):
    tools_here = not hasattr(bpy.types.Scene, "vibecut_tools")
    if tools_here:
        tl.register_props()
        tl.register()
    fn.register_props()
    fn.register()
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
        fn.unregister()
        fn.unregister_props()
        if tools_here:
            tl.unregister()
            tl.unregister_props()
        _wipe()
