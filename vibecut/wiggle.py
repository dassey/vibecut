import json
import math
import os

import bmesh
import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix


def _load_sibling(name):
    if __package__:
        return __import__(__package__ + "." + name, fromlist=[name])
    import importlib.util as _ilu
    import sys as _sys
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = _ilu.module_from_spec(spec)
    _sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wj = _load_sibling("wigglejoint")
tools = _load_sibling("tools")
partseam = _load_sibling("partseam")

COLL = "VibeCut Wiggle Joints"
OF = "vc_wiggle_of"
JOINT = "vc_wiggle_joint"
MADE = "vc_wiggle_made"
SEG = "vc_wiggle_seg"
COLOUR = (1.0, 0.45, 0.05, 1.0)

_seen = {}
_quiet = False


def options(scene):
    return dict(bend=scene.vibecut_wg_bend, clear=scene.vibecut_wg_clear, widest=scene.vibecut_wg_widest,
                vee=scene.vibecut_wg_shape == 'VEE', size=scene.vibecut_wg_size / 100.0)


def target(ctx):
    ob = ctx.view_layer.objects.active
    if ob is None or ob.type != 'MESH':
        return None
    return ob.get(OF) or (None if ob.get(tools.FIN_PROP) is not None else ob)


def joints_of(model):
    c = bpy.data.collections.get(COLL)
    obs = [o for o in c.objects if o.get(JOINT) and o.get(OF) == model] if c else []
    return sorted(obs, key=lambda o: o.name)


def result_of(model):
    return next((o for o in bpy.context.scene.objects if o.get(MADE) and o.get(OF) == model), None)


def preview_of(model):
    return next((o for o in bpy.context.scene.objects if o.get(tools.PREVIEW_PROP) and o.get(OF) == model), None)


def _drop(ob):
    me = ob.data
    bpy.data.objects.remove(ob)
    if me.users == 0:
        bpy.data.meshes.remove(me)


def _collection(scene):
    coll = bpy.data.collections.get(COLL) or bpy.data.collections.new(COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def _material():
    mat = bpy.data.materials.get(COLL)
    if mat is None:
        mat = bpy.data.materials.new(COLL)
        mat.diffuse_color = COLOUR
    return mat


def look_at(model, scene):
    bpy.context.view_layer.update()
    co, tri = tools.world_triangles(model)
    if len(tri) < 4:
        raise RuntimeError("%s is empty" % model.name)
    co = co * tools.mm_per_unit(scene)
    key = (model.name, len(co), len(tri), tuple(np.round(co.min(0), 4)), tuple(np.round(co.max(0), 4)),
           round(float(np.abs(co).sum()), 1))
    if _seen.get("key") != key:
        if tools._volume(co, tri) < 0:
            tri = tri[:, ::-1].copy()
        _seen.clear()
        _seen.update(key=key, model=wj.Model(co, tri))
    return _seen["model"]


def spots_of(m, o):
    k = json.dumps(o, sort_keys=True)
    if _seen.get("asked") != k:
        _seen.update(asked=k, spots=m.spots(o))
    return _seen["spots"]


def _matrix(j, mm):
    return Matrix.Translation((j["x"] / mm, j["y"] / mm, 0.0)) @ Matrix.Rotation(j["yaw"], 4, 'Z')


def show(j, model, scene, bench, ob=None):
    mm = tools.mm_per_unit(scene)
    V, T = wj.gap(j, bench)
    me = bpy.data.meshes.new("Wiggle Joint")
    me.from_pydata((V / mm).tolist(), [], T.tolist())
    me.materials.append(_material())
    if ob is None:
        ob = bpy.data.objects.new("Wiggle Joint 01", me)
        _collection(scene).objects.link(ob)
        ob[OF] = model
        ob.color = COLOUR
        ob.lock_location[2] = True
        ob.lock_rotation[0] = ob.lock_rotation[1] = True
        ob.hide_render = True
    else:
        old = ob.data
        ob.data = me
        if old.users == 0:
            bpy.data.meshes.remove(old)
    ob.matrix_world = _matrix(j, mm)
    ob[JOINT] = json.dumps(j)
    return ob


def read_back(ob, scene):
    mm = tools.mm_per_unit(scene)
    j = json.loads(ob[JOINT])
    M = ob.matrix_world
    u = M.to_3x3().col[0]
    x, y, yaw = M.translation.x * mm, M.translation.y * mm, math.atan2(u.y, u.x)
    big = M.to_3x3().determinant()
    big = abs(big) ** (1 / 3)
    turned = abs(math.remainder(yaw - j["yaw"], 2 * math.pi))
    moved = math.hypot(x - j["x"], y - j["y"]) > 0.01 or turned > 1e-3 or abs(big - 1) > 1e-3
    j.update(x=x, y=y, yaw=yaw)
    return j, moved, big


def refit(model, scene, only=None, force=False, turn=False):
    obs = only if only is not None else joints_of(model)
    todo, bad = [], []
    for ob in obs:
        j, moved, big = read_back(ob, scene)
        if moved or force or turn:
            todo.append((ob, j, big if moved else None))
    if not todo:
        return bad
    m, o = look_at(model, scene), options(scene)
    bench = partseam.Bench()
    try:
        for ob, j, big in todo:
            if turn:
                j["yaw"] += math.pi
            most = j["n"]["R"] * big if big is not None and abs(big - 1) > 1e-3 else None
            new = m.joint(j["x"], j["y"], j["yaw"], o, None, None, most)
            if new is None:
                bad.append(ob.name)
            else:
                show(new, model, scene, bench, ob)
    finally:
        bench.close()
    bpy.context.view_layer.update()
    return bad


def place(model, scene, count=0):
    m, o = look_at(model, scene), options(scene)
    spots = spots_of(m, o)
    count = count or wj.suggest(spots, o)
    new = wj.place(m, spots, count, o)
    for ob in joints_of(model):
        _drop(ob)
    out = []
    bench = partseam.Bench()
    try:
        for i, j in enumerate(new):
            ob = show(j, model, scene, bench)
            ob.name = "Wiggle Joint %02d" % (i + 1)
            out.append(ob)
    finally:
        bench.close()
    bpy.context.view_layer.update()
    return out, count


def add_at(model, scene, x, y):
    j = look_at(model, scene).click(x, y, options(scene))
    if j is None:
        return None
    bench = partseam.Bench()
    try:
        ob = show(j, model, scene, bench)
    finally:
        bench.close()
    bpy.context.view_layer.update()
    return ob


def at_spot(model, scene, x, y):
    for ob in joints_of(model):
        j = read_back(ob, scene)[0]
        dx, dy = x - j["x"], y - j["y"]
        s = dx * math.cos(j["yaw"]) + dy * math.sin(j["yaw"])
        t = -dx * math.sin(j["yaw"]) + dy * math.cos(j["yaw"])
        if -0.5 * j["n"]["gap"] - 1 < s < 0.5 * j["n"]["gap"] + 1 and j["y0"] < t < j["y1"]:
            return ob
    return None


def _mesh_minus(model, tool_me, solver, weld):
    dg = bpy.context.evaluated_depsgraph_get()
    base = bpy.data.meshes.new_from_object(model.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    bm = bmesh.new()
    bm.from_mesh(base)
    if weld:
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(model.dimensions) * 2e-6)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(base)
    bm.free()
    mats = list(base.materials)
    scene = bpy.data.scenes.new("vc_wiggle")
    a, b = bpy.data.objects.new("vc_a", base), bpy.data.objects.new("vc_b", tool_me)
    try:
        a.matrix_world = model.matrix_world
        scene.collection.objects.link(a)
        scene.collection.objects.link(b)
        md = a.modifiers.new("vc", 'BOOLEAN')
        md.operation, md.solver, md.object = 'DIFFERENCE', solver, b
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            me = bpy.data.meshes.new_from_object(a.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        while len(me.materials) > len(mats):
            me.materials.pop()
        return me
    finally:
        bpy.data.objects.remove(a)
        bpy.data.objects.remove(b)
        bpy.data.meshes.remove(base)
        bpy.data.scenes.remove(scene)


def cut(model, scene):
    mm = tools.mm_per_unit(scene)
    obs = joints_of(model)
    if not obs:
        raise RuntimeError("Place the joints first")
    bad = refit(model, scene)
    if bad:
        raise RuntimeError("Too little material where it is now: %s. Move it, or delete it" % ", ".join(bad))
    joints = [read_back(o, scene)[0] for o in obs]
    for i, a in enumerate(joints):
        for k in range(i):
            if wj.clash(joints[k], a, 0.4):
                raise RuntimeError("%s and %s run into each other. Move them apart, or delete one" % (
                    obs[k].name, obs[i].name))
    co, tri = tools.world_triangles(model)
    weld = tools._open_edge_count(tri) > 0
    if weld and tools._open_edge_count(tools._welded(co, tri)[0]):
        raise RuntimeError("The model has holes. Run Prep New Model first (top of the Clean tab)")
    before = len(tools.split_bodies(co, tri)[0])
    V, T, up = [], [], 0
    for o in obs:
        c, t = tools.world_triangles(o)
        V.append(c)
        T.append(t + up)
        up += len(c)
    me = None
    tool = bpy.data.meshes.new("vc_gap")
    tool.from_pydata(np.concatenate(V).tolist(), [], np.concatenate(T).tolist())
    try:
        for solver in ('MANIFOLD', 'EXACT'):
            me = _mesh_minus(model, tool, solver, weld)
            ob = bpy.data.objects.new(model.name + " wiggly", me)
            scene.collection.objects.link(ob)
            ob.matrix_world = model.matrix_world
            bpy.context.view_layer.update()
            c2, t2 = tools.world_triangles(ob)
            c2 = c2 * mm
            links = tools.split_bodies(c2, t2)[0] if len(t2) else []
            if len(links) > before:
                break
            _drop(ob)
            ob = None
    finally:
        bpy.data.meshes.remove(tool)
    if ob is None:
        raise RuntimeError("The cut did not work on this model. Run Prep New Model first (top of the Clean tab)")
    seg = np.zeros(len(c2), np.int32)
    for k, t in enumerate(links):
        seg[t.ravel()] = k
    a = me.attributes.new(SEG, 'INT', 'POINT')
    a.data.foreach_set("value", seg)
    ts = seg[t2[:, 0]]
    if tools._volume(c2, t2) < 0:
        t2 = t2[:, ::-1].copy()
    pairs = wj.sides(c2, t2, ts, joints)
    made, stuck = [], []
    for o, j, ab in zip(obs, joints, pairs):
        if ab[0] == ab[1]:
            stuck.append(o.name)
            continue
        p = wj.Pair(c2, t2, ts, j, ab)
        c = wj.to_world(j, [(j["n"]["pivot"], 0, j["z"])])[0]
        made.append(dict(name=o.name, a=ab[0], b=ab[1], at=[float(x) for x in c], bend=p.bend(), held=p.held(),
                         space=float(p.nearest()), on_bed=j["on_bed"], R=j["n"]["R"]))
    ob[OF], ob[MADE], ob[tools.IN_PLACE_PROP] = model, json.dumps(made), True
    report = dict(joints=made, stuck=stuck, links=len(links), before=before,
                  holes=min(tools._open_edge_count(t2), tools._open_edge_count(tools._welded(c2, t2)[0])),
                  size=[float(x) for x in c2.max(0) - c2.min(0)])
    return ob, report


def cut_text(rep):
    J = rep["joints"]
    if not J:
        return ["Cut, but nothing came free. Press Back to One Piece and move the joints."]
    lo = min(min(j["bend"]) for j in J)
    hi = max(max(j["bend"]) for j in J)
    lines = ["%d joint%s. Each bends %s degrees to either side." % (
        len(J), "" if len(J) == 1 else "s", "%.0f" % lo if hi - lo < 1 else "%.0f to %.0f" % (lo, hi)),
        "Try it with the Wiggle slider."]
    if rep["stuck"]:
        lines.append("Did NOT come free (the body still hangs together there): %s." % ", ".join(rep["stuck"]))
    loose = [j["name"] for j in J if not j["held"]]
    if loose:
        lines.append("May slip apart: %s. Use a bigger ball or less bend." % ", ".join(loose))
    air = [j["name"] for j in J if not j["on_bed"]]
    if air:
        lines.append("The belly does not lie flat at %s, so that ball starts in the air and may stick. Better: "
                     "Back to One Piece, then Flat Bottom, then place again." % ", ".join(air))
    if rep["holes"]:
        lines.append("The result has holes. Run Prep New Model on the original first.")
    lines.append("Print it as one piece, lying as it lies now, with supports OFF.")
    return lines


def pose(co, seg, made, share):
    n = int(seg.max()) + 1
    M = {int(np.bincount(seg, minlength=n).argmax()): np.eye(4)}
    todo = list(made)
    while todo:
        j = next((j for j in todo if (j["a"] in M) != (j["b"] in M)), None)
        if j is None:
            break
        todo.remove(j)
        fro, to, way = (j["a"], j["b"], 1) if j["a"] in M else (j["b"], j["a"], -1)
        a = math.radians(share * min(j["bend"])) * way
        c, R = np.array(j["at"]), np.eye(4)
        R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        R[:3, 3] = c - R[:3, :3] @ c
        M[to] = M[fro] @ R
    out = co.copy()
    for k, m in M.items():
        w = seg == k
        out[w] = co[w] @ m[:3, :3].T + m[:3, 3]
    return out


def try_it(model, scene, share):
    made = result_of(model)
    if made is None:
        return
    show_ob = preview_of(model)
    if abs(share) < 0.005:
        if show_ob is not None:
            _drop(show_ob)
        made.hide_set(False)
        return
    if show_ob is None:
        show_ob = bpy.data.objects.new("VibeCut Wiggle Preview", made.data.copy())
        scene.collection.objects.link(show_ob)
        show_ob[OF], show_ob[tools.PREVIEW_PROP] = model, made
        show_ob.matrix_world = made.matrix_world
        show_ob.hide_select = True
        made.hide_set(True)
    me = made.data
    n = len(me.vertices)
    co, seg = np.empty(n * 3, np.float32), np.empty(n, np.int32)
    me.vertices.foreach_get("co", co)
    me.attributes[SEG].data.foreach_get("value", seg)
    mm = tools.mm_per_unit(scene)
    W = np.array(made.matrix_world, dtype=float)
    I = np.linalg.inv(W)
    P = (co.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]) * mm
    P = pose(P, seg, json.loads(made[MADE]), share) / mm
    P = P @ I[:3, :3].T + I[:3, 3]
    show_ob.data.vertices.foreach_set("co", P.astype(np.float32).ravel())
    show_ob.data.update()


def _set_quietly(scene, **kw):
    global _quiet
    _quiet = True
    try:
        for k, v in kw.items():
            setattr(scene, "vibecut_wg_" + k, v)
    finally:
        _quiet = False


def back(model, scene, forget=False):
    _set_quietly(scene, share=0.0)
    for ob in (preview_of(model), result_of(model)):
        if ob is not None:
            _drop(ob)
    model.hide_set(False)
    for ob in joints_of(model):
        if forget:
            _drop(ob)
        else:
            ob.hide_set(False)


def _say(ctx, lines):
    ctx.scene.vibecut_wg_status = "\n".join(lines)


def _see_through(ctx, on):
    for area in (ctx.screen.areas if ctx.screen else ()):
        if area.type == 'VIEW_3D':
            sh = area.spaces.active.shading
            if sh.type == 'SOLID':
                sh.show_xray = on
                if on:
                    sh.xray_alpha = 0.4
                    if sh.color_type == 'MATERIAL':
                        continue
                    sh.color_type = 'OBJECT'


def _activate(ctx, ob):
    for o in ctx.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    ctx.view_layer.objects.active = ob


def placed_text(m, obs, asked, scene):
    big = float(m.size.max())
    lines = []
    if not obs:
        flat = "It has to lie on its belly the way it will be printed, thick enough for a ball joint " \
               "(about 11 mm wide and 9 mm high)."
        return ["No place for a joint found. " + flat] + _size_text(big)
    lines.append("%d joint%s placed%s." % (len(obs), "" if len(obs) == 1 else "s", "" if len(obs) == asked else
                                           ", more do not fit"))
    lines.append("Orange is what gets cut out. Move a joint with G, turn it with R then Z, delete it with X.")
    air = sum(not json.loads(o[JOINT])["on_bed"] for o in obs)
    if air:
        lines.append("At %d of them the belly does not lie flat on the bed. Use Flat Bottom first: then every "
                     "ball starts on the bed and prints much better." % air)
    bend = [json.loads(o[JOINT])["n"]["bend"] for o in obs]
    if min(bend) < scene.vibecut_wg_bend - 2:
        lines.append("The body is wide, so some bend only %.0f degrees. For more: Open to the Sides, or a wider "
                     "Widest Slice." % min(bend))
    return lines + _size_text(big)


def _size_text(big):
    if big > 400 or big < 25:
        return ["The model is %.0f mm long. Scale it to the size you will print first (Print tab > Size & "
                "Shape)." % big]
    return []


class _Wiggle(bpy.types.Operator):
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and target(ctx) is not None

    def execute(self, ctx):
        win = ctx.window
        if win:
            win.cursor_modal_set('WAIT')
        try:
            return self.work(ctx, target(ctx), ctx.scene)
        except RuntimeError as e:
            _say(ctx, [str(e)])
            self.report({'WARNING'}, str(e))
            return {'CANCELLED'}
        finally:
            if win:
                win.cursor_modal_restore()


class VIBECUT_OT_wiggle_place(_Wiggle):
    """Put ball joints along the body, evenly and where the body is slim.
    The model has to lie the way it will be printed. Nothing is cut yet;
    joints that were there are placed anew"""
    bl_idname = "vibecut.wiggle_place"
    bl_label = "Place Joints"

    def work(self, ctx, model, scene):
        back(model, scene)
        obs, asked = place(model, scene)
        _set_quietly(scene, count=max(1, len(obs)))
        _activate(ctx, model)
        _see_through(ctx, bool(obs))
        _say(ctx, placed_text(_seen["model"], obs, asked, scene))
        return {'FINISHED'}


class VIBECUT_OT_wiggle_flip(_Wiggle):
    """Turn the selected joints round, so that the ball sits on the other
    side. With no joint selected, all of them"""
    bl_idname = "vibecut.wiggle_flip"
    bl_label = "Flip Ball Side"

    def work(self, ctx, model, scene):
        obs = joints_of(model)
        obs = [o for o in obs if o.select_get()] or obs
        bad = refit(model, scene, obs, turn=True)
        _say(ctx, ["No room the other way round: %s" % ", ".join(bad)] if bad else ["Turned round."])
        return {'FINISHED'}


class VIBECUT_OT_wiggle_cut(_Wiggle):
    """Cut the joints. The pieces come out already together, as one object
    to print in one go. Your model is kept, hidden"""
    bl_idname = "vibecut.wiggle_cut"
    bl_label = "Cut the Joints"

    def work(self, ctx, model, scene):
        old = result_of(model)
        if old is not None:
            back(model, scene)
        ob, rep = cut(model, scene)
        for o in joints_of(model) + [model]:
            o.hide_set(True)
        _activate(ctx, ob)
        _see_through(ctx, False)
        lines = cut_text(rep)
        _say(ctx, lines)
        self.report({'INFO'}, lines[0])
        return {'FINISHED'}


class VIBECUT_OT_wiggle_back(_Wiggle):
    """Throw the cut away and show the whole model with its joints again"""
    bl_idname = "vibecut.wiggle_back"
    bl_label = "Back to One Piece"

    def work(self, ctx, model, scene):
        back(model, scene)
        _activate(ctx, model)
        _see_through(ctx, bool(joints_of(model)))
        _say(ctx, ["Whole again. Move the joints, change the settings, then cut again."])
        return {'FINISHED'}


class VIBECUT_OT_wiggle_clear(_Wiggle):
    """Take all the joints away"""
    bl_idname = "vibecut.wiggle_clear"
    bl_label = "Remove All Joints"

    def work(self, ctx, model, scene):
        back(model, scene, forget=True)
        _activate(ctx, model)
        _see_through(ctx, False)
        _say(ctx, [])
        return {'FINISHED'}


class VIBECUT_OT_wiggle_export(_Wiggle):
    """Save the wiggly model as one STL, unbent, in millimetres"""
    bl_idname = "vibecut.wiggle_export"
    bl_label = "Export STL"
    bl_options = {'REGISTER'}

    def work(self, ctx, model, scene):
        ob = result_of(model)
        if ob is None:
            raise RuntimeError("Cut the joints first")
        folder = tools.default_export_folder([model])
        out = tools.export_stls([ob], folder, scene, on_bed=True, bodies=False)
        _say(ctx, ["Saved %s" % out[0]["file"], "Print it as one piece with supports OFF. When it is cold, "
                   "wiggle every joint gently until it comes free."])
        self.report({'INFO'}, "Saved " + out[0]["file"])
        return {'FINISHED'}


class VIBECUT_OT_wiggle_click(bpy.types.Operator):
    """Click on the body, a leg or a tail to put a joint there. Click a joint
    to take it away. Right-click or Esc when done"""
    bl_idname = "vibecut.wiggle_click"
    bl_label = "Add or Remove by Click"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and target(ctx) is not None

    def invoke(self, ctx, event):
        wm = ctx.window_manager
        if wm.vibecut_wg_clicking:
            wm.vibecut_wg_clicking = False
            return {'FINISHED'}
        model = target(ctx)
        if result_of(model) is not None:
            back(model, ctx.scene)
        _activate(ctx, model)
        _see_through(ctx, True)
        wm.vibecut_wg_clicking = True
        self._model, self._down = model.name, False
        ctx.workspace.status_text_set("Click: add a joint   |   Click a joint: remove it   |   Right-click: done")
        _say(ctx, ["Click where the body should bend. Click a joint to take it away. Right-click when done."])
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _end(self, ctx):
        ctx.window_manager.vibecut_wg_clicking = False
        ctx.workspace.status_text_set(None)
        for a in ctx.screen.areas:
            a.tag_redraw()
        return {'FINISHED'}

    def cancel(self, ctx):
        self._end(ctx)

    def modal(self, ctx, event):
        model = bpy.data.objects.get(self._model)
        if not ctx.window_manager.vibecut_wg_clicking or model is None or ctx.mode != 'OBJECT':
            return self._end(ctx)
        if event.type in {'RIGHTMOUSE', 'ESC', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            return self._end(ctx)
        if event.type != 'LEFTMOUSE':
            return {'PASS_THROUGH'}
        if event.value == 'RELEASE' and self._down:
            self._down = False
            return {'RUNNING_MODAL'}
        if event.value not in {'PRESS', 'DOUBLE_CLICK'}:
            return {'PASS_THROUGH'}
        region = self._region(ctx, event)
        if region is None:
            return {'PASS_THROUGH'}
        self._down = True
        self._click(ctx, model, region, event)
        return {'RUNNING_MODAL'}

    @staticmethod
    def _region(ctx, event):
        x, y = event.mouse_x, event.mouse_y
        for a in ctx.screen.areas:
            if a.type == 'VIEW_3D' and a.x <= x < a.x + a.width and a.y <= y < a.y + a.height:
                hit = [r for r in a.regions if r.x <= x < r.x + r.width and r.y <= y < r.y + r.height
                       and r.width > 1 and r.height > 1]
                if all(r.type == 'WINDOW' for r in hit):
                    for r in hit:
                        return r, a.spaces.active.region_3d, (x - r.x, y - r.y)
        return None

    def _click(self, ctx, model, region, event):
        reg, rv, at = region
        o = view3d_utils.region_2d_to_origin_3d(reg, rv, at)
        d = view3d_utils.region_2d_to_vector_3d(reg, rv, at)
        inv = model.matrix_world.inverted()
        ok, loc, _n, _f = model.ray_cast(inv @ o, (inv.to_3x3() @ d).normalized())
        if not ok:
            return
        scene = ctx.scene
        p = (model.matrix_world @ loc) * tools.mm_per_unit(scene)
        old = at_spot(model, scene, p.x, p.y)
        if old is not None:
            _drop(old)
            _say(ctx, ["Joint taken away. %d left." % len(joints_of(model))])
        else:
            ob = add_at(model, scene, p.x, p.y)
            if ob is None:
                _say(ctx, ["No room for a joint there: too thin, or too low."])
                return
            ob.select_set(False)
            _say(ctx, ["Joint added, %d now. Ball %.0f mm across." % (
                len(joints_of(model)), 2 * json.loads(ob[JOINT])["n"]["R"])])
        _set_quietly(scene, count=max(1, len(joints_of(model))))
        bpy.ops.ed.undo_push(message="Wiggle joint")
        for a in ctx.screen.areas:
            a.tag_redraw()


def _changed(self, ctx):
    model = target(ctx) if not _quiet else None
    if model is None or ctx.mode != 'OBJECT' or not joints_of(model) or result_of(model) is not None:
        return
    bad = refit(model, ctx.scene, force=True)
    _say(ctx, ["Do not fit any more like this: %s" % ", ".join(bad)] if bad else ["Joints changed."])


def _count_changed(self, ctx):
    model = target(ctx) if not _quiet else None
    if model is None or ctx.mode != 'OBJECT' or not joints_of(model) or result_of(model) is not None:
        return
    obs, asked = place(model, ctx.scene, ctx.scene.vibecut_wg_count)
    _say(ctx, placed_text(_seen["model"], obs, asked, ctx.scene))


def _share_changed(self, ctx):
    model = target(ctx) if not _quiet else None
    if model is not None and ctx.mode == 'OBJECT':
        try_it(model, ctx.scene, ctx.scene.vibecut_wg_share / 100.0)


def _wrap(col, text, width):
    import textwrap
    for i, line in enumerate(text.split("\n")):
        for k, part in enumerate(textwrap.wrap(line, width) or [""]):
            col.label(text=part, icon='INFO' if i == 0 and k == 0 else 'BLANK1')


class VIBECUT_PT_wiggle(bpy.types.Panel):
    bl_label = "Wiggly Joints"
    bl_idname = "VIBECUT_PT_wiggle"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Cut"
    bl_order = 12
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, ctx):
        L, S = self.layout, ctx.scene
        if ctx.mode != 'OBJECT':
            L.label(text="Tab out of Edit Mode first.", icon='INFO')
            return
        model = target(ctx)
        if model is None:
            L.label(text="Click your model first.", icon='INFO')
            return
        made = result_of(model)
        if made is None:
            self.before(ctx, L, S, model)
        else:
            c = L.column(align=True)
            c.label(text="Try it:")
            c.prop(S, "vibecut_wg_share", slider=True)
            c = L.column(align=True)
            c.scale_y = 1.4
            c.operator("vibecut.wiggle_export", icon='EXPORT')
            L.operator("vibecut.wiggle_back", icon='LOOP_BACK')
        if S.vibecut_wg_status:
            _wrap(L.box().column(align=True), S.vibecut_wg_status, max(24, int(ctx.region.width / 7.5)))

    def before(self, ctx, L, S, model):
        obs = joints_of(model)
        if not obs:
            c = L.column(align=True)
            c.label(text="1. Lay it on its belly, make it flat:")
            r = c.row(align=True)
            r.prop(S.vibecut_tools, "bottom_cut", text="Cut Off")
            r.operator("vibecut.tool_flat_bottom", text="Flat Bottom")
            L.label(text="2. Joints:")
        c = L.column(align=True)
        r = c.row(align=True)
        r.scale_y = 1.4
        r.operator("vibecut.wiggle_place", text="Place Joints Again" if obs else "Place Joints", icon='LINKED')
        if obs:
            r.operator("vibecut.wiggle_clear", text="", icon='X')
            c.prop(S, "vibecut_wg_count", slider=True)
        on = ctx.window_manager.vibecut_wg_clicking
        c.operator("vibecut.wiggle_click", text="Stop Clicking" if on else "Add or Remove by Click",
                   icon='RESTRICT_SELECT_OFF', depress=on)
        if obs:
            c.operator("vibecut.wiggle_flip", icon='ARROW_LEFTRIGHT')
            if ctx.space_data and ctx.space_data.type == 'VIEW_3D':
                c.prop(ctx.space_data.shading, "show_xray", text="See Through", icon='XRAY')
        r = L.row()
        r.alignment = 'LEFT'
        r.prop(S, "vibecut_wg_more", emboss=False, icon='TRIA_DOWN' if S.vibecut_wg_more else 'TRIA_RIGHT')
        if S.vibecut_wg_more:
            c = L.column(align=True)
            c.prop(S, "vibecut_wg_bend")
            c.prop(S, "vibecut_wg_shape", text="")
            if S.vibecut_wg_shape == 'STRAIGHT':
                c.prop(S, "vibecut_wg_widest")
            c.prop(S, "vibecut_wg_clear")
            c.prop(S, "vibecut_wg_size", slider=True)
        if obs:
            r = L.row()
            r.scale_y = 1.4
            r.operator("vibecut.wiggle_cut", icon='MOD_BOOLEAN')


_classes = (VIBECUT_OT_wiggle_place, VIBECUT_OT_wiggle_click, VIBECUT_OT_wiggle_flip, VIBECUT_OT_wiggle_cut,
            VIBECUT_OT_wiggle_back, VIBECUT_OT_wiggle_clear, VIBECUT_OT_wiggle_export, VIBECUT_PT_wiggle)
_props = ("count", "bend", "shape", "widest", "clear", "size", "share", "more", "status")


def register_props():
    S, P = bpy.types.Scene, bpy.props
    S.vibecut_wg_count = P.IntProperty(
        name="Joints", default=3, min=1, max=30, soft_max=15, update=_count_changed,
        description="How many joints along the body. They are placed anew, so joints you moved by hand go back")
    S.vibecut_wg_bend = P.FloatProperty(
        name="Bend (degrees)", default=15.0, min=5.0, max=30.0, precision=0, step=100, update=_changed,
        description="How far every joint turns to each side. More = wider slices")
    S.vibecut_wg_shape = P.EnumProperty(
        name="Slice", default='STRAIGHT', update=_changed, items=(
            ('STRAIGHT', "Straight Slice", "The same width all the way across"),
            ('VEE', "Open to the Sides", "Narrow in the middle, wider at the sides. Bends far even on a wide "
                                          "body")))
    S.vibecut_wg_widest = P.FloatProperty(
        name="Widest Slice (mm)", default=5.0, min=1.0, max=15.0, precision=1, step=50, update=_changed,
        description="A straight slice never gets wider than this. On a wide body it then bends less")
    S.vibecut_wg_clear = P.FloatProperty(
        name="Space Round the Ball (mm)", default=0.4, min=0.15, max=1.0, precision=2, step=5, update=_changed,
        description="Room between ball and socket. More if your prints come out stuck together, less if they "
                    "rattle")
    S.vibecut_wg_size = P.FloatProperty(
        name="Ball Size (%)", default=100.0, min=40.0, max=100.0, precision=0, step=100, update=_changed,
        description="100 = the biggest ball that fits, which is the strongest")
    S.vibecut_wg_share = P.FloatProperty(
        name="Wiggle", default=0.0, min=-100.0, max=100.0, precision=0, subtype='PERCENTAGE',
        update=_share_changed, options={'SKIP_SAVE'},
        description="Bend the whole chain to see how it moves. Only a preview: the STL is always saved straight")
    S.vibecut_wg_more = P.BoolProperty(name="Joint settings", default=False)
    S.vibecut_wg_status = P.StringProperty(default="")
    bpy.types.WindowManager.vibecut_wg_clicking = P.BoolProperty(default=False, options={'SKIP_SAVE'})


def unregister_props():
    for n in _props:
        delattr(bpy.types.Scene, "vibecut_wg_" + n)
    del bpy.types.WindowManager.vibecut_wg_clicking


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
